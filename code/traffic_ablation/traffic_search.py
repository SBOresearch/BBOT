"""Section 4.3 optimizer runs and their checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from time import perf_counter

import numpy as np

from run_io import save_json
from turbo_lf_core import TrustRegion, ei_point, sobol_points, tr_bounds
from turbo_lf_efficient import EfficientTurboGP

Q = 32
HF = "BBOT-HF-penalty"
RAW = "BBOT-raw-penalty"
COV = "BBOT-cov-penalty"
METHODS = (HF, RAW, COV)
LF_FEEDBACK = (RAW, COV)
MULTI = LF_FEEDBACK
REGIONAL_METHODS = METHODS
STOP = None


def append_corrected(temp, discrepancy, pending, point, corrected, noise):
    """Condition using the latent discrepancy column, in squared NRMSE units."""
    inputs = np.vstack([*pending, point])
    column = discrepancy.posterior_covariance(inputs, point)[:, 0]
    if not np.isfinite(column).all():
        raise ArithmeticError("Nonfinite discrepancy covariance")
    completed = len(temp.X) - len(pending)
    cross = np.r_[np.zeros(completed), column[:-1]]
    temp.append(point, corrected, noise + max(0.0, column[-1]), cross)


class Paused(Exception):
    pass


@dataclass
class State:
    X: np.ndarray
    Y: np.ndarray
    X_low: np.ndarray
    Y_low: np.ndarray
    trace: list = field(default_factory=list)
    pending: list = field(default_factory=list)
    active_start: int = 0
    region: dict = None
    theta: list = None
    delta_theta: list = None
    delta_noise: float = 1e-5
    mf_hyperparameters: dict = None
    best_counts: list = None
    solver_warnings: int = 0

    @classmethod
    def load(cls, path, dim, read):
        data = read(path, {})
        for name in ("X", "X_low"):
            data[name] = np.asarray(data.get(name, []), dtype=float).reshape(-1, dim)
        for name in ("Y", "Y_low"):
            data[name] = np.asarray(data.get(name, []), dtype=float)
        return cls(**data)

    def store(self, path):
        data = vars(self).copy()
        for name in ("X", "Y", "X_low", "Y_low"):
            data[name] = data[name].tolist()
        save_json(path, data)

    def add(self, points, response, high):
        points = np.atleast_2d(points)
        values = [r.value for r in response]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite simulator objective")
        if high:
            if not len(self.Y) or min(values) < self.Y.min():
                self.best_counts = response[int(np.argmin(values))].counts
            self.X = np.vstack((self.X, points))
            self.Y = np.r_[self.Y, values]
        else:
            self.X_low = np.vstack((self.X_low, points))
            self.Y_low = np.r_[self.Y_low, values]


class Run:
    def __init__(self, traffic, method, seed, cap, ratio, folder, workers, read, write, q=Q, result_metadata=None):
        self.t, self.method, self.seed = traffic, method, seed
        self.cap = cap
        self.q = q
        self.result_metadata = result_metadata or {}
        self.lf_cap = cap if method in MULTI else 0
        self.ratio = ratio
        self.folder = folder
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.workers = workers
        self.write = write
        self.checkpoint = folder / "checkpoint.json"
        self.state = State.load(self.checkpoint, traffic.dim, read)
        self.previous_seconds = self.state.trace[-1]["elapsed_s"] if self.state.trace else 0.0
        self.started = perf_counter()
        local = method in REGIONAL_METHODS
        self.region = (TrustRegion(**self.state.region) if self.state.region else
                       TrustRegion(traffic.dim, self.q)) if local else None

    def keep(self, stage):
        s = self.state
        s.region = asdict(self.region) if self.region else None
        row = {"stage": stage, "step": len(s.trace), "hf": len(s.Y), "lf": len(s.Y_low),
               "best_hf": float(s.Y.min()), "charged_cost": len(s.Y) + self.ratio * len(s.Y_low),
               "elapsed_s": self.previous_seconds + perf_counter() - self.started,
               "trust_region": self.region.length if self.region else None}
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

    def complete_batch(self, points, paired=False, low=None):
        s = self.state
        self.ensure_unique(points, s.X)
        if len(s.Y) + len(points) > self.cap or (paired and len(s.Y_low) + len(points) > self.lf_cap):
            raise RuntimeError("Batch would exceed a fidelity quota")
        assert self.ratio > 0
        if paired:
            self.ensure_unique(points, s.X_low)
        self.status("running", stage="simulating", hf_in_flight=len(points))
        high = list(self.pool.map(self.t.high, points))
        if paired:
            s.add(points, list(self.pool.map(self.t.low, points)) if low is None else low, False)
        s.add(points, high, True)
        return [r.value for r in high]

    def initialize(self):
        points = sobol_points(self.t.initial, self.t.dim, self.seed)
        self.complete_batch(points, self.method in MULTI)
        self.keep("initial")

    def restart(self):
        s = self.state
        n = len(s.Y)
        count = min(self.t.initial, self.cap - n)
        candidates = sobol_points(64, self.t.dim, self.seed + 100_000 + n)
        used = {self.t.key(x) for x in s.X}
        points = []
        for x in candidates:
            key = self.t.key(x)
            if key not in used:
                points.append(x)
                used.add(key)
                if len(points) == count:
                    break
        if len(points) != count:
            raise RuntimeError("Too few distinct Sobol restart points")
        self.complete_batch(points, self.method in LF_FEEDBACK)
        s.active_start = n
        s.theta = s.delta_theta = None
        s.delta_noise = 1e-5
        self.region = TrustRegion(self.t.dim, self.q)
        self.keep("restart")

    def ei_batch(self, gp, best, seed, count):
        s = self.state
        local_x, local_y = s.X[s.active_start:], s.Y[s.active_start:]
        bounds = (np.zeros(self.t.dim), np.ones(self.t.dim))
        if self.region:
            bounds = tr_bounds(gp, local_x, local_y, self.region)
        temp = gp.temporary_copy()
        noise = gp.learned_noise * gp.scale ** 2
        error = None
        if self.method == COV:
            assert len(s.Y) == len(s.Y_low)
            np.testing.assert_array_equal(local_x, s.X_low[s.active_start:])
            error = EfficientTurboGP(local_x, local_y - s.Y_low[s.active_start:],
                                     theta=s.delta_theta, noise_start=s.delta_noise).fit()
            s.delta_theta = error.theta.tolist()
            s.delta_noise = error.learned_noise
        points, low = [], []
        occupied = {self.t.key(x) for x in s.X}
        for j in range(count):
            pending = points if points else None
            point, info = ei_point(temp, best, *bounds, seed + j, occupied,
                                   key=self.t.key, pending=pending)
            s.solver_warnings += sum(not start["success"] for start in info["solver_starts"])
            if self.method == HF:
                if j + 1 < count:
                    temp.append(point, float(temp.predict_mean(point)[0]), noise)
            else:
                if len(s.Y_low) + len(low) >= self.lf_cap:
                    raise RuntimeError("LF evaluation budget exhausted")
                lf = self.t.low(point)
                low.append(lf)
                if self.method == RAW:
                    temp.append(point, lf.value, noise)
                else:
                    corrected = lf.value + float(error.predict_mean(point)[0])
                    append_corrected(temp, error, points, point, corrected, noise)
            points.append(point)
            occupied.add(self.t.key(point))
        return np.asarray(points), low

    def next_batch(self):
        s = self.state
        if self.region and self.region.restart:
            self.restart()
            return
        count = min(self.q, self.cap - len(s.Y))
        seed = self.seed + 1009 * len(s.Y)
        local_x, local_y = s.X[s.active_start:], s.Y[s.active_start:]
        best = float(local_y.min())
        self.status("running", stage="selecting")
        gp = EfficientTurboGP(local_x, local_y, theta=s.theta).fit()
        s.theta = gp.theta.tolist()
        points, low = self.ei_batch(gp, best, seed, count)
        hf = self.complete_batch(points, self.method in LF_FEEDBACK, low)
        if self.region:
            self.region.update(best, hf)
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
        assert len(s.Y) == self.cap and len(s.Y_low) == self.lf_cap
        initial = sobol_points(self.t.initial, self.t.dim, self.seed)
        np.testing.assert_array_equal(s.X[:self.t.initial], initial)
        if self.method in MULTI:
            np.testing.assert_array_equal(s.X_low[:self.t.initial], initial)
        best = int(np.argmin(s.Y))
        rows = [{"link_id": link, "observed_count": target, "simulated_count": count}
                for link, target, count in zip(self.t.links, self.t.targets, s.best_counts)]
        self.write(self.folder / "best_link_counts.csv", tuple(rows[0]), rows)
        result = {"case": self.t.case, "method": self.method, "seed": self.seed, **s.trace[-1],
                  "initial_hf": self.t.initial, "lf_cost": self.ratio,
                  "best_od": self.t.key(s.X[best]), "solver_warnings": s.solver_warnings,
                  **self.result_metadata}
        save_json(self.folder / "result.json", result)
        self.status("complete")
        (self.folder / "failure.json").unlink(missing_ok=True)
        return "complete", result
