"""Synthetic HF-only and parallel MF-MES baselines."""
from dataclasses import asdict, dataclass
from functools import partial
import json
import time

import synthetic_core as pilot
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.spatial.distance import cdist, pdist
from turbo_lf_core import TrustRegion, ts_batch


CLASSIC = ("KB", "CL-min", "CL-max", "LP")
HF_ONLY = (*CLASSIC, "Vanilla BO", "Random Search", "SAASBO", "TuRBO-TS")
SAAS_NUTS = {"warmup_steps": 32, "num_samples": 16, "thinning": 16, "max_tree_depth": 6}


def maximize_penalized_ei(gp, best, seed, occupied, pending, lipschitz):
    mean, variance = gp.predict(pending)
    radius = (mean - best) / lipschitz
    scale = np.sqrt(np.maximum(variance, 1e-12 * gp.scale ** 2)) / lipschitz

    def penalty(points):
        return log_ndtr((cdist(points, pending) - radius) / scale).sum(axis=-1)

    def objective(x):
        value, gradient = pilot.negative_log_ei_gradient(x, gp, best)
        diff = x - pending
        distance = np.linalg.norm(diff, axis=1).clip(1e-12)
        z = (distance - radius) / scale
        log_cdf = log_ndtr(z)
        slope = np.exp(-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) - log_cdf) / scale
        return value - log_cdf.sum(), gradient - (slope / distance) @ diff

    pool = pilot.sobol_points(512, occupied.shape[1], seed)
    pool = pool[cdist(pool, occupied).min(axis=1) > pilot.DUPLICATE_TOL]
    mean, variance = gp.predict(pool)
    scores = pilot.log_expected_improvement(mean, variance, best) - np.log(gp.scale) + penalty(pool)
    indices = np.argsort(scores)[-10:][::-1]
    winner, winner_score = pool[indices[0]], scores[indices[0]]
    missed = 0
    for index in indices:
        fit = minimize(objective, pool[index], method="L-BFGS-B", jac=True,
                       bounds=[(0, 1)] * pool.shape[1], options={"maxiter": 100, "maxls": 40})
        if not fit.success:
            fit = minimize(objective, fit.x, method="L-BFGS-B", jac=True,
                           bounds=[(0, 1)] * pool.shape[1], options={"maxiter": 200, "maxls": 60})
        missed += int(not fit.success)
        if np.isfinite(fit.fun) and -fit.fun > winner_score and np.min(cdist(fit.x[None, :], occupied)) > pilot.DUPLICATE_TOL:
            winner, winner_score = fit.x, -fit.fun
    return winner, missed


def lipschitz_estimate(gp, seed):
    def gradient_norm(points):
        differences = gp.X[None, :, :] - np.atleast_2d(points)[:, None, :]
        distance = np.sqrt(5 * np.sum((differences / gp.lengthscales) ** 2, axis=-1))
        weight = (5 / 3) * gp.variance * (1 + distance) * np.exp(-distance) * gp.alpha
        gradient = gp.scale * np.einsum("ij,ijk->ik", weight, differences) / gp.lengthscales ** 2
        return np.linalg.norm(gradient, axis=-1)

    points = np.vstack((pilot.sobol_points(512, gp.X.shape[1], seed), gp.X))
    norms = gradient_norm(points)
    selected = int(norms.argmax())
    fit = minimize(lambda x: -gradient_norm(x)[0], points[selected], method="L-BFGS-B",
                   bounds=[(0, 1)] * points.shape[1], options={"maxiter": 75})
    return max(float(norms[selected]), -float(fit.fun), 1e-7 * gp.scale)


def classic_batch(method, gp, Y, count, seed):
    best = float(Y.min())
    lie = float(Y.max()) if method == "CL-max" else best
    dimension = gp.X.shape[1]
    lower, upper = np.zeros(dimension), np.ones(dimension)
    observation_noise = gp.learned_noise * gp.scale ** 2
    pending = []
    unresolved = 0
    temp = gp.temporary_copy()
    if method == "LP":
        lipschitz = lipschitz_estimate(gp, seed + 19)
    for offset in range(count):
        occupied = np.vstack([gp.X, *pending]) if pending else gp.X
        if method == "LP" and pending:
            point, missed = maximize_penalized_ei(
                gp, best, seed + offset, occupied, np.array(pending), lipschitz,
            )
        else:
            point, missed = pilot.maximize_logei(temp, best, lower, upper, seed + offset, occupied)
        unresolved += missed
        pending.append(point)
        if method != "LP" and offset + 1 < count:
            value = float(temp.predict(point)[0][0]) if method == "KB" else lie
            temp.append(point, value, observation_noise)
    return np.array(pending), unresolved


@dataclass
class RunState:
    X: np.ndarray
    Y: np.ndarray
    X_low: np.ndarray
    Y_low: np.ndarray
    trace: list
    theta: list = None
    mf_hyperparameters: dict = None
    pending: list = None
    virtual_time: int = 0
    unresolved: int = 0
    active_start: int = 0
    trust_region: dict = None

    @classmethod
    def load(cls, path, dimension):
        state = json.loads(path.read_text()) if path.exists() else {}
        for key in ("X", "X_low"):
            state[key] = np.array(state.get(key, []), dtype=float).reshape(-1, dimension)
        for key in ("Y", "Y_low"):
            state[key] = np.array(state.get(key, []), dtype=float)
        state.setdefault("trace", [])
        state.setdefault("pending", [])
        return cls(**state)

    def checkpoint(self, path):
        data = vars(self).copy()
        for key in ("X", "Y", "X_low", "Y_low"):
            data[key] = data[key].tolist()
        pilot.save_json(path, data)


def one_run(job, root, budget, scale_by_case):
    case, bias, method, seed = job
    dimension, _, _, optimum = pilot.CASES[case]
    folder = root / "runs" / pilot.job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.json"
    state = RunState.load(checkpoint, dimension)
    region = None
    if method == "TuRBO-TS":
        region = TrustRegion(**state.trust_region) if state.trust_region else TrustRegion(dimension, pilot.BATCH)
    if state.trace:
        pilot.save_json(folder / "status.json", {**state.trace[-1], "status": "running", "budget": budget})
    started = time.perf_counter()
    elapsed = state.trace[-1]["elapsed_s"] if state.trace else 0.0
    cost_cap = 11 * budget
    lf = partial(pilot.low, case, level=bias, scale=scale_by_case[case]["hf_sd"])

    def record(stage):
        best = float(state.Y.min())
        state.trust_region = asdict(region) if region else None
        row = {"stage": stage, "step": len(state.trace), "hf": len(state.Y),
               "lf": len(state.Y_low), "best_hf": best,
               "simple_regret": max(0.0, best - optimum), "charged_cost": (10 * len(state.Y) + len(state.Y_low)) / 10,
               "elapsed_s": elapsed + time.perf_counter() - started, "virtual_time_ticks": state.virtual_time,
               "trust_region": region.length if region else None}
        state.trace.append(row)
        state.checkpoint(checkpoint)
        pilot.write_trace(folder / "trace.csv", state.trace)
        pilot.save_json(folder / "status.json", {**row, "status": "running", "budget": budget})
        pilot.pause_if_requested()

    def complete(points, high):
        if high:
            values = pilot.hf(case, points)
            state.X = np.vstack([state.X, points])
            state.Y = np.r_[state.Y, values]
        else:
            state.X_low = np.vstack([state.X_low, points])
            state.Y_low = np.r_[state.Y_low, lf(points)]

    if not len(state.Y):
        design = pilot.sobol_points(pilot.INITIAL_HF, dimension, seed)
        complete(design, True)
        if bias is not None:
            complete(design, False)
        record("initial")

    if method == "parallel MF-MES":
        from table5_mfmes_cached import mes_search
        mes_search(state, seed, budget, cost_cap, record, complete)
    else:
        while len(state.Y) < budget:
            if region and region.restart:
                state.active_start = len(state.Y)
                size = min(pilot.INITIAL_HF, budget - len(state.Y))
                design = pilot.distinct_design(size, dimension, seed + 100_000 + len(state.Y), state.X)
                complete(design, True)
                region = TrustRegion(dimension, pilot.BATCH)
                state.theta = None
                record("restart")
                continue

            count = min(pilot.BATCH, budget - len(state.Y))
            round_seed = seed + 1009 * len(state.Y)
            prior_best = state.Y[state.active_start:].min()
            points, missed = suggest_hf_batch(method, state, region, count, round_seed)
            assert cdistance_ok(points, state.X)
            state.unresolved += missed
            complete(points, True)
            if region:
                region.update(prior_best, state.Y[-count:])
            record("batch")

    result = {"case": case, "lf_bias": bias, "method": method, "seed": seed,
              "initial_hf": pilot.INITIAL_HF, "reference_optimum": optimum,
              "best_normalized_input": state.X[state.Y.argmin()].tolist(),
              "batches": sum(row["stage"] == "batch" for row in state.trace),
              "restarts": sum(row["stage"] == "restart" for row in state.trace),
              "unconfirmed_solver_starts": state.unresolved, **state.trace[-1]}
    return result


def cdistance_ok(new, previous):
    return bool(np.all(cdist(new, previous) > pilot.DUPLICATE_TOL) and np.all(pdist(new) > pilot.DUPLICATE_TOL))


def suggest_hf_batch(method, state, region, count, seed):
    if method == "Random Search":
        rng = np.random.default_rng(seed)
        points = []
        occupied = state.X
        while len(points) < count:
            point = rng.random((1, state.X.shape[1]))
            if np.min(cdist(point, occupied)) > pilot.DUPLICATE_TOL:
                points.append(point[0])
                occupied = np.vstack((occupied, point))
        return np.asarray(points), 0

    if method == "SAASBO":
        from table5_botorch_baselines import saasbo_batch
        return saasbo_batch(state.X, state.Y, count, seed, SAAS_NUTS)

    active_x, active_y = state.X[state.active_start:], state.Y[state.active_start:]
    gp = pilot.EfficientTurboGP(active_x, active_y, theta=state.theta).fit()
    state.theta = gp.theta.tolist()
    if method == "TuRBO-TS":
        points, _ = ts_batch(gp, active_x, active_y, region, count, seed, archive=state.X,
                             duplicate_tol=pilot.DUPLICATE_TOL)
        return points, 0
    if method == "Vanilla BO":
        from table5_botorch_baselines import joint_logei_batch
        return joint_logei_batch(gp, count, seed)
    return classic_batch(method, gp, state.Y, count, seed)

