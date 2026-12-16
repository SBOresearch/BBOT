"""LP optimization runs and their checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from run_io import save_json
from turbo_lf_core import sobol_points
from local_penalization import select_batch
from turbo_lf_efficient import EfficientTurboGP

Q = 32
STOP = None


class Paused(Exception):
    pass


@dataclass
class State:
    X: np.ndarray
    Y: np.ndarray
    trace: list = field(default_factory=list)
    theta: list = None
    best_counts: list = None
    solver_warnings: int = 0

    @classmethod
    def load(cls, path, dim, read):
        data = read(path, {})
        data["X"] = np.asarray(data.get("X", []), dtype=float).reshape(-1, dim)
        data["Y"] = np.asarray(data.get("Y", []), dtype=float)
        return cls(**data)

    def store(self, path):
        data = vars(self).copy()
        for name in ("X", "Y"):
            data[name] = data[name].tolist()
        save_json(path, data)

    def add(self, points, response):
        points = np.atleast_2d(points)
        values = [r.value for r in response]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite simulator objective")
        if not len(self.Y) or min(values) < self.Y.min():
            self.best_counts = response[int(np.argmin(values))].counts
        self.X = np.vstack((self.X, points))
        self.Y = np.r_[self.Y, values]


class Run:
    def __init__(self, traffic, seed, cap, folder, workers, read, write, q=Q, result_metadata=None):
        self.t, self.seed = traffic, seed
        self.cap = cap
        self.q = q
        self.result_metadata = result_metadata or {}
        self.folder = folder
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.workers = workers
        self.write = write
        self.checkpoint = folder / "checkpoint.json"
        self.state = State.load(self.checkpoint, traffic.dim, read)
        self.previous_seconds = self.state.trace[-1]["elapsed_s"] if self.state.trace else 0.0
        self.started = perf_counter()

    def keep(self, stage):
        s = self.state
        row = {"stage": stage, "step": len(s.trace), "hf": len(s.Y), "lf": 0,
               "best_hf": float(s.Y.min()), "charged_cost": len(s.Y),
               "elapsed_s": self.previous_seconds + perf_counter() - self.started,
               "trust_region": None}
        s.trace.append(row)
        s.store(self.checkpoint)
        self.write(self.folder / "trace.csv", tuple(row), s.trace)
        self.status("running")

    def status(self, state, **extra):
        row = self.state.trace[-1] if self.state.trace else {"stage": "initializing", "hf": 0, "lf": 0}
        save_json(self.folder / "status.json", {**row, "status": state, **extra})

    def ensure_unique(self, points, previous):
        keys = {self.t.key(x) for x in points}
        if len(keys) != len(points) or not keys.isdisjoint({self.t.key(x) for x in previous}):
            raise RuntimeError("Repeated OD at the same fidelity after rounding to 0.1")

    def complete_batch(self, points):
        s = self.state
        self.ensure_unique(points, s.X)
        if len(s.Y) + len(points) > self.cap:
            raise RuntimeError("Batch would exceed the HF quota")
        self.status("running", stage="simulating", hf_in_flight=len(points))
        s.add(points, list(self.pool.map(self.t.high, points)))

    def initialize(self):
        self.complete_batch(sobol_points(self.t.initial, self.t.dim, self.seed))
        self.keep("initial")

    def next_batch(self):
        s = self.state
        count = min(self.q, self.cap - len(s.Y))
        seed = self.seed + 1009 * len(s.Y)
        self.status("running", stage="selecting")
        gp = EfficientTurboGP(s.X, s.Y, theta=s.theta).fit()
        s.theta = gp.theta.tolist()
        points, warnings = select_batch(gp, float(s.Y.min()), count, seed, self.t.key)
        s.solver_warnings += warnings
        self.complete_batch(points)
        self.keep("batch")

    def execute(self):
        s = self.state
        self.status("running")
        if STOP.is_set():
            raise Paused()
        if not s.trace:
            self.initialize()
        while len(s.Y) < self.cap:
            if STOP.is_set():
                raise Paused()
            self.next_batch()
        assert len(s.Y) == self.cap
        initial = sobol_points(self.t.initial, self.t.dim, self.seed)
        np.testing.assert_array_equal(s.X[:self.t.initial], initial)
        best = int(np.argmin(s.Y))
        rows = [{"link_id": link, "observed_count": target, "simulated_count": count}
                for link, target, count in zip(self.t.links, self.t.targets, s.best_counts)]
        self.write(self.folder / "best_link_counts.csv", tuple(rows[0]), rows)
        result = {"case": self.t.case, "method": "LP", "seed": self.seed, **s.trace[-1],
                  "initial_hf": self.t.initial, "lf_cost": 0.0,
                  "best_od": self.t.key(s.X[best]), "solver_warnings": s.solver_warnings,
                  **self.result_metadata}
        save_json(self.folder / "result.json", result)
        self.status("complete")
        (self.folder / "failure.json").unlink(missing_ok=True)
        return "complete", result
