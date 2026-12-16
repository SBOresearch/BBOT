"""Five BBOT variants on the Section 4.2 synthetic benchmarks."""
import csv
from dataclasses import asdict
from functools import partial
from io import StringIO
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from gp import log_expected_improvement, negative_log_ei_gradient
from turbo_lf_core import TrustRegion, sobol_points, tr_bounds
from turbo_lf_efficient import EfficientTurboGP
from turbo_lf_fullcov_update import append_error_covariance


CASES = {
    "Ackley-20": (20, -32.768, 32.768, 0.0),
    "Rastrigin-20": (20, -5.12, 5.12, 0.0),
}
BIAS_LEVELS = (0.25, 1.0)
REFERENCE_SEED = 2401
REFERENCE_N = 2048
INITIAL_HF = 32
BATCH = 32
DUPLICATE_TOL = 1e-6
STOP_FLAG = None
METHODS = ("BBOT-HF", "BBOT-mean", "BBOT", "BBOT-mean-PEI", "BBOT-PEI")
PEI_METHODS = {"BBOT-mean-PEI", "BBOT-PEI"}
FULL_COVARIANCE_METHODS = {"BBOT", "BBOT-PEI"}


class PauseRequested(Exception):
    pass


def pause_if_requested():
    if STOP_FLAG is not None and STOP_FLAG.is_set():
        raise PauseRequested()


def hf(case, z):
    z = np.atleast_2d(z)
    _, lower, upper, _ = CASES[case]
    x = lower + (upper - lower) * z
    if case == "Ackley-20":
        return 20 + np.e - 20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2, axis=1))) - np.exp(
            np.mean(np.cos(2 * np.pi * x), axis=1)
        )
    if case == "Rastrigin-20":
        return np.sum(x ** 2 + 10 * (1 - np.cos(2 * np.pi * x)), axis=1)
    raise ValueError(case)


def low(case, z, level, scale):
    z = np.atleast_2d(z)
    centered = z - 0.5
    weights = np.ones(z.shape[1])
    weights[1::2] = -1
    divisor = np.sqrt(z.shape[1])
    u = centered.sum(axis=1) / divisor
    v = centered @ weights / divisor
    return hf(case, z) + level * scale * (np.sin(2 * np.pi * u) + 0.5 * np.cos(4 * np.pi * v))


def reference_info():
    records = {}
    for case, (dimension, _, _, _) in CASES.items():
        design = sobol_points(REFERENCE_N, dimension, REFERENCE_SEED)
        truth = hf(case, design)
        scale = float(truth.std())
        levels = {}
        for level in BIAS_LEVELS:
            auxiliary = low(case, design, level, scale)
            levels[str(level)] = {
                "pearson": float(np.corrcoef(truth, auxiliary)[0, 1]),
                "spearman": float(spearmanr(truth, auxiliary).statistic),
                "bias_rmse_in_hf_sd": float(np.sqrt(np.mean((truth - auxiliary) ** 2)) / scale),
            }
        records[case] = {"hf_sd": scale, "lf_agreement": levels}
    return records


def save_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(15):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(0.03)


def save_json(path, value):
    save_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def distinct_design(size, dimension, seed, archive):
    if not len(archive):
        return sobol_points(size, dimension, seed)
    design = sobol_points(max(64, size), dimension, seed)
    admissible = design[np.min(cdist(design, archive), axis=1) > DUPLICATE_TOL]
    if len(admissible) < size:
        raise RuntimeError("Restart Sobol design has too few distinct points")
    return admissible[:size]


PEI_FLOOR = 1e-16


def pei_log_factors(half_sq_distances):
    return np.log(-np.expm1(-np.maximum(half_sq_distances, PEI_FLOOR)))


def pei_log_penalty_gradient(x, pending, lengths):
    offset = (x - pending) / lengths
    half_sq = 0.5 * np.sum(offset * offset, axis=1)
    valid = half_sq > PEI_FLOOR
    weight = np.zeros_like(half_sq)
    a = half_sq[valid]
    weight[valid] = np.exp(-a) / -np.expm1(-a)
    return float(pei_log_factors(half_sq).sum()), (weight @ offset) / lengths


def negative_penalized_logei(x, gp, incumbent, pending, lengths):
    value, gradient = negative_log_ei_gradient(x, gp, incumbent)
    penalty, derivative = pei_log_penalty_gradient(x, pending, lengths)
    return value - penalty, gradient - derivative


def maximize_logei(gp, incumbent, lo, hi, seed, occupied, pending=None):
    pool = lo + (hi - lo) * sobol_points(512, len(lo), seed)
    pool = pool[np.min(cdist(pool, occupied), axis=1) > DUPLICATE_TOL]
    if not len(pool):
        raise RuntimeError("No admissible acquisition candidate")
    mean, var = gp.predict(pool)
    scores = log_expected_improvement(mean, var, incumbent)
    objective = negative_log_ei_gradient
    if pending is not None:
        lengths = gp.lengthscales
        half_sq = 0.5 * cdist(pool / lengths, pending / lengths, metric="sqeuclidean")
        scores += pei_log_factors(half_sq).sum(axis=1)
        objective = partial(negative_penalized_logei, pending=pending, lengths=lengths)
    top = np.argsort(scores)[-10:][::-1]
    best_score = float(scores[top[0]])
    best_point = pool[top[0]]
    unconfirmed = 0
    for index in top:
        fitted = minimize(
            objective, pool[index], args=(gp, incumbent), jac=True,
            method="L-BFGS-B", bounds=list(zip(lo, hi)),
            options={"maxiter": 100, "maxls": 40, "ftol": 1e-9, "gtol": 1e-5},
        )
        if not fitted.success:
            fitted = minimize(
                objective, fitted.x, args=(gp, incumbent), jac=True,
                method="L-BFGS-B", bounds=list(zip(lo, hi)),
                options={"maxiter": 200, "maxls": 60, "ftol": 1e-9, "gtol": 1e-5},
            )
        unconfirmed += int(not fitted.success)
        if np.isfinite(fitted.fun) and np.min(cdist(fitted.x[None, :], occupied)) > DUPLICATE_TOL:
            score = float(log_expected_improvement(*gp.predict(fitted.x), incumbent)[0])
            if pending is not None:
                score += pei_log_penalty_gradient(fitted.x, pending, lengths)[0]
            if score > best_score:
                best_point = fitted.x
                best_score = score
    return best_point, unconfirmed


def write_trace(path, trace):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
    writer.writeheader()
    writer.writerows(trace)
    save_text(path, stream.getvalue())


def one_run(job, root, budget, scales):
    case, level, method, seed = job
    use_lf = method != "BBOT-HF"
    valid_bias = level in BIAS_LEVELS if use_lf else level is None
    if method not in METHODS or not valid_bias:
        raise ValueError(f"Invalid method and LF setting: {method}, {level}")
    dim, _, _, optimum = CASES[case]
    name = job_name(job)
    folder = root / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.json"
    prior = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    X = np.asarray(prior.get("X", []), dtype=float).reshape(-1, dim)
    Y = np.asarray(prior.get("Y", []), dtype=float)
    LF = np.asarray(prior.get("LF", []), dtype=float)
    trace = prior.get("trace", [])
    active_start = prior.get("active_start", 0)
    region = TrustRegion(**prior["region"]) if prior else TrustRegion(dim, BATCH)
    gp_theta = prior.get("gp_theta")
    delta_theta = prior.get("delta_theta")
    delta_noise = prior.get("delta_noise", 1e-5)
    unconfirmed = prior.get("unconfirmed", 0)
    start = time.perf_counter()
    prior_elapsed = prior.get("elapsed_s", 0)
    scale = scales[case]["hf_sd"]
    start_hf = len(Y)

    def record(stage):
        nonlocal trace
        elapsed = prior_elapsed + time.perf_counter() - start
        value = float(Y.min())
        trace.append({
            "stage": stage, "step": len(trace), "hf": len(Y), "lf": len(LF),
            "charged_cost": (10 * len(Y) + len(LF)) / 10, "best_hf": value,
            "simple_regret": max(0.0, value - optimum), "active_hf": len(Y) - active_start,
            "trust_region": region.length, "elapsed_s": elapsed,
        })
        snapshot = {
            "X": X.tolist(), "Y": Y.tolist(), "LF": LF.tolist(),
            "trace": trace, "active_start": active_start, "region": asdict(region),
            "gp_theta": None if gp_theta is None else list(gp_theta),
            "delta_theta": None if delta_theta is None else list(delta_theta),
            "delta_noise": delta_noise, "unconfirmed": unconfirmed, "elapsed_s": elapsed,
        }
        save_json(checkpoint, snapshot)
        write_trace(folder / "trace.csv", trace)
        save_json(folder / "status.json", {**trace[-1], "status": "running", "budget": budget})
        pause_if_requested()

    if not len(Y):
        X = sobol_points(INITIAL_HF, dim, seed)
        Y = hf(case, X)
        if use_lf:
            LF = low(case, X, level, scale)
        record("initial")

    while len(Y) < budget:
        if region.restart:
            active_start = len(Y)
            size = min(INITIAL_HF, budget - len(Y))
            design = distinct_design(size, dim, seed + 100_000 + len(Y), X)
            values = hf(case, design)
            X = np.vstack([X, design])
            Y = np.r_[Y, values]
            if use_lf:
                LF = np.r_[LF, low(case, design, level, scale)]
            region = TrustRegion(dim, BATCH)
            gp_theta = delta_theta = None
            delta_noise = 1e-5
            record("restart")
            continue

        current_x, current_y = X[active_start:], Y[active_start:]
        gp = EfficientTurboGP(current_x, current_y, theta=gp_theta).fit()
        gp_theta = gp.theta.copy()
        incumbent = float(current_y.min())
        noise_raw = gp.learned_noise * gp.scale ** 2
        lo, hi = tr_bounds(gp, current_x, current_y, region)
        if use_lf:
            error = EfficientTurboGP(
                current_x, current_y - LF[active_start:], theta=delta_theta,
                noise_start=delta_noise,
            ).fit()
            delta_theta = error.theta.copy()
            delta_noise = error.learned_noise
        temp = gp.temporary_copy()
        points = []
        low_values = []
        count = min(BATCH, budget - len(Y))
        for j in range(count):
            occupied = np.vstack([X, *points]) if points else X
            pending = np.asarray(points) if method in PEI_METHODS and points else None
            point, failed = maximize_logei(temp, incumbent, lo, hi, seed + 1009 * len(Y) + j,
                                           occupied, pending=pending)
            unconfirmed += failed
            if use_lf:
                auxiliary = float(low(case, point, level, scale)[0])
                low_values.append(auxiliary)
                corrected = auxiliary + float(error.predict(point)[0][0])
                if method in FULL_COVARIANCE_METHODS:
                    append_error_covariance(temp, error, len(current_y), point, corrected, noise_raw, points)
                else:
                    temp.append(point, corrected, noise_raw)
            else:
                pseudo = float(temp.predict(point)[0][0])
                temp.append(point, pseudo, noise_raw)
            points.append(point)
        values = hf(case, points)
        region.update(incumbent, values)
        X = np.vstack([X, points])
        Y = np.r_[Y, values]
        LF = np.r_[LF, low_values]
        record("batch")

    assert len(Y) == budget and len(LF) == (budget if use_lf else 0)
    best_value = float(Y.min())
    result = {
        "case": case, "lf_bias": level, "method": method, "seed": seed,
        "initial_hf": INITIAL_HF, "hf": len(Y), "lf": len(LF), "simple_regret": max(0.0, best_value - optimum),
        "best_hf": best_value, "reference_optimum": optimum, "initial_regret": trace[0]["simple_regret"],
        "best_normalized_input": X[Y.argmin()].tolist(),
        "restarts": sum(r["stage"] == "restart" for r in trace),
        "batches": sum(r["stage"] == "batch" for r in trace),
        "elapsed_s": trace[-1]["elapsed_s"], "resumed_from_hf": start_hf, "unconfirmed_solver_starts": unconfirmed,
    }
    return result


def job_name(job):
    case, level, method, seed = job
    bias = "HF-only" if level is None else f"lambda-{level:g}"
    return f"{seed}_{case}_{bias}_{method}"

