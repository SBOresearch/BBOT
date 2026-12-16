"""Parallel MF-MES with one joint GP prediction per completion event.

The conditional covariance and the observation integration use the same
regression-adjusted information-gain estimator as BoTorch's single-observation
qMultiFidelityMaxValueEntropy. The Gumbel posterior maximum is discretized on
the proposal pool and bounded below by the best completed HF observation.
"""
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtri
from scipy.spatial.distance import cdist
import torch
from gpytorch import settings

from synthetic_core import BATCH, DUPLICATE_TOL, sobol_points
from table5_botorch_baselines import append_fidelity, eligible_pool, entropy_model, tensor


OBSERVATION_VARIANCE = 1e-5
FULL_FIT_LIMIT = 2560
THINNED_FIT_SIZE = 1024
FACTORIZATION_REUSE_ABOVE = 800


class ExactPosteriorCache:
    """Reuse the Cholesky factor while the fitted kernel remains fixed."""

    def __init__(self):
        self.fit_count = None
        self.num_high = 0
        self.num_low = 0

    def matern(self, first, second, scales):
        radius = np.sqrt(5) * cdist(first / scales, second / scales)
        return (1 + radius + radius ** 2 / 3) * np.exp(-radius)

    def kernel(self, first, second):
        dist = self.matern(first[:, :-1], second[:, :-1], self.length_high)
        low_first = first[:, -1] == 0
        low_second = second[:, -1] == 0
        if low_first.any() and low_second.any():
            dist[np.ix_(low_first, low_second)] += self.matern(
                first[low_first, :-1], second[low_second, :-1], self.length_low,
            )
        return self.output_scale * dist

    def training_kernel(self, points):
        cov = np.asfortranarray(self.kernel(points, points))
        cov.flat[::len(cov) + 1] += OBSERVATION_VARIANCE
        return cov

    def predict(self, model, state, query):
        new_fit = state.mf_hyperparameters["fit_completed"]
        if new_fit != self.fit_count:
            covar = model.covar_module.base_kernel.kernels[0]
            self.length_high = covar.covar_module_unbiased.lengthscale.detach().numpy().reshape(-1)
            self.length_low = covar.covar_module_biased.lengthscale.detach().numpy().reshape(-1)
            self.output_scale = float(model.covar_module.outputscale)
            self.mean = float(model.mean_module.constant)
            self.num_high = self.num_low = 0

        points = np.vstack((append_fidelity(state.X[self.num_high:], 1), append_fidelity(state.X_low[self.num_low:], 0)))
        values = np.r_[state.Y[self.num_high:], state.Y_low[self.num_low:]]
        if new_fit != self.fit_count:
            self.points = points
            self.values = values
            self.factor = cholesky(self.training_kernel(points), lower=True, overwrite_a=True, check_finite=False)
            self.fit_count = new_fit
        elif len(points):
            size = len(self.points)
            projected = solve_triangular(self.factor, self.kernel(self.points, points), lower=True, check_finite=False)
            block = self.training_kernel(points) - projected.T @ projected
            factor = np.zeros((size + len(points), size + len(points)), order="F")
            factor[:size, :size] = self.factor
            factor[size:, :size] = projected.T
            factor[size:, size:] = cholesky(block, lower=True, check_finite=False)
            self.factor = factor
            self.points = np.vstack((self.points, points))
            self.values = np.r_[self.values, values]
        self.num_high, self.num_low = len(state.Y), len(state.Y_low)
        normalized = -(self.values - self.values.mean()) / max(float(self.values.std(ddof=1)), 1e-10)
        response = cho_solve((self.factor, True), normalized - self.mean, check_finite=False)
        cross = self.kernel(self.points, query)
        projected = solve_triangular(self.factor, cross, lower=True, check_finite=False)
        return self.mean + cross.T @ response, self.kernel(query, query) - projected.T @ projected


def sample_optima(mean, variance, best, rng):
    sd = np.sqrt(np.maximum(variance, 1e-8))
    bounds = (np.min(mean - 8 * sd), np.max(mean + 8 * sd))
    samples = []
    for prediction in mean:
        quantiles = [
            brentq(lambda v: log_ndtr((v - prediction) / sd).sum() - np.log(p), *bounds)
            for p in (0.25, 0.5, 0.75)
        ]
        scale = (quantiles[2] - quantiles[0]) / (np.log(-np.log(0.25)) - np.log(-np.log(0.75)))
        location = quantiles[1] + scale * np.log(-np.log(0.5))
        samples.append(np.maximum(best, location + scale * rng.gumbel(size=8)))
    return np.asarray(samples).T


def estimate_gain(high_mean, high_variance, observation_variance, covariance, optima, nodes):
    """Estimate conditional information gain for a scalar noisy observation."""
    shift = covariance / np.sqrt(observation_variance)
    residual = np.sqrt(np.maximum(high_variance - shift ** 2, 1e-10))
    gaps = optima[:, None, :, None] - high_mean[None, None, :, :]
    conditional = (gaps - nodes[None, :, None, None] * shift) / residual
    original = gaps / np.sqrt(high_variance)
    log_ratio = np.maximum(log_ndtr(conditional), -23.025850929940457)
    log_ratio -= np.maximum(log_ndtr(original), -23.025850929940457)
    log_observation = 0.5 * (np.log(2 * np.pi * observation_variance) + nodes[:, None, None] ** 2)
    h1 = np.exp(log_ratio) * (log_observation[None] - log_ratio)
    h1_mean = h1.mean(axis=(0, 1))
    h0_mean = log_observation.mean(axis=0)
    h0 = 0.5 * np.log(2 * np.pi * np.e * observation_variance)
    cov = ((h1 - h1_mean) * (log_observation - h0_mean)).mean(axis=(0, 1))
    sd_product = np.sqrt(log_observation.var(axis=0, ddof=1) * h1.var(axis=(0, 1), ddof=1))
    beta = np.divide(cov, sd_product, out=np.zeros_like(cov), where=sd_product > 1e-20)
    return h0 - h1_mean + beta * (h0_mean - h0)


def condition_trials(mean, covariance, pending_indices, seed):
    if not pending_indices:
        return mean[None], covariance.diagonal().copy(), None
    indices = np.asarray(pending_indices)
    lower = cholesky(covariance[np.ix_(indices, indices)] + OBSERVATION_VARIANCE * np.eye(len(indices)), lower=True)
    effects = solve_triangular(lower, covariance[indices, :], lower=True, check_finite=False).T
    quantiles = sobol_points(4, len(indices), seed)
    fantasies = mean + ndtri(quantiles.clip(1e-8, 1 - 1e-8)) @ effects.T
    variance = covariance.diagonal() - np.square(effects).sum(axis=1)
    return fantasies, variance, effects


def select_multiple(state, seed, budget, cost_cap, free, spent, factor_cache):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    design = eligible_pool(state, seed)
    count = len(design)
    points = np.vstack((append_fidelity(design, 0), append_fidelity(design, 1)))
    old_pending = [job["x"] + [job["fidelity"]] for job in state.pending]
    pending_indices = list(range(2 * count, 2 * count + len(old_pending)))
    query = np.vstack((points, old_pending)) if old_pending else points
    gp = entropy_model(state, FULL_FIT_LIMIT, THINNED_FIT_SIZE)
    max_cholesky = 8192 if len(state.Y) + len(state.Y_low) > FULL_FIT_LIMIT else settings.max_cholesky_size.value()
    if len(state.Y) + len(state.Y_low) > FACTORIZATION_REUSE_ABOVE:
        mean, covariance = factor_cache.predict(gp, state, query)
    else:
        with torch.no_grad(), settings.max_cholesky_size(max_cholesky):
            posterior = gp.posterior(tensor(query))
            mean = posterior.mean[:, 0].numpy()
            covariance = posterior.distribution.covariance_matrix.numpy()
    target = np.tile(np.arange(count, 2 * count), 2)
    obs = np.arange(2 * count)
    eligible = np.r_[cdist(design, state.X_low).min(axis=1) > DUPLICATE_TOL,
                     cdist(design, state.X).min(axis=1) > DUPLICATE_TOL]
    if old_pending:
        eligible &= cdist(points, old_pending).min(axis=1) > DUPLICATE_TOL
    high_pending = sum(job["fidelity"] for job in state.pending)
    n_high = len(state.Y) + high_pending
    n_low = len(state.Y_low) + len(state.pending) - high_pending
    durations = np.repeat([1, 10], count)
    nodes = ndtri(sobol_points(32, 1, seed + 2)[:24, 0].clip(1e-8, 1 - 1e-8))
    raw = np.r_[state.Y, state.Y_low]
    best = -(state.Y.min() - raw.mean()) / max(float(raw.std(ddof=1)), 1e-10)
    for k in range(free):
        valid = eligible & (spent + durations <= cost_cap)
        if n_high >= budget:
            valid[count:] = False
        if n_low >= budget:
            valid[:count] = False
        if not np.any(valid):
            break
        means, variances, effects = condition_trials(mean, covariance, pending_indices, seed + k)
        vars_f = np.maximum(variances, 1e-10)
        optima = sample_optima(means[:, count:2 * count], vars_f[count:2 * count], best, rng)
        cov = covariance[obs, target].copy()
        if effects is not None:
            cov -= np.sum(effects[obs] * effects[target], axis=-1)
        gains = estimate_gain(means[:, target], vars_f[target], vars_f[obs] + OBSERVATION_VARIANCE, cov, optima, nodes)
        costs = durations / 10
        adjusted = np.where(gains >= 0, gains / costs, gains * costs).mean(axis=0)
        scores = np.where(valid & np.isfinite(adjusted), adjusted, -np.inf)
        if not np.isfinite(scores).any():
            raise RuntimeError("MF-MES computed no finite admissible information gain")
        selected = int(scores.argmax())
        pending_indices.append(selected)
        eligible[selected] = False
        fidelity = int(selected >= count)
        duration = int(durations[selected])
        spent += duration
        n_high += fidelity
        n_low += 1 - fidelity
        state.pending.append({"x": points[selected, :-1].tolist(), "fidelity": fidelity,
                              "finish": state.virtual_time + duration})


def mes_search(state, seed, budget, cost_cap, record, complete):
    factor_cache = ExactPosteriorCache()
    while True:
        high_in_progress = sum(job["fidelity"] for job in state.pending)
        allocated_high = len(state.Y) + high_in_progress
        allocated_low = len(state.Y_low) + len(state.pending) - high_in_progress
        spent = 10 * allocated_high + allocated_low
        can_schedule = (allocated_high < budget or allocated_low < budget) and spent < cost_cap
        free = BATCH - len(state.pending)
        if can_schedule and free:
            select_multiple(state, seed + 1009 * (state.virtual_time + 1), budget, cost_cap, free, spent, factor_cache)
        if not state.pending:
            if len(state.Y) != budget or len(state.Y_low) != budget:
                raise RuntimeError("MF-MES stopped before completing both fidelity quotas")
            return
        state.virtual_time = min(job["finish"] for job in state.pending)
        finished = [job for job in state.pending if job["finish"] == state.virtual_time]
        state.pending = [job for job in state.pending if job["finish"] > state.virtual_time]
        for fidelity in (0, 1):
            points = [job["x"] for job in finished if job["fidelity"] == fidelity]
            if points:
                complete(np.asarray(points), bool(fidelity))
        record("evaluation_event")
