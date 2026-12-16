"""Local penalization, using the rule from the archived synthetic LP baseline."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr

from turbo_lf_core import ei_point, sobol_points


def lipschitz_estimate(gp, seed):
    def gradient_norm(points):
        differences = gp.X[None, :, :] - np.atleast_2d(points)[:, None, :]
        distance = np.sqrt(5 * np.sum((differences / gp.lengthscales) ** 2, axis=-1))
        weights = (5 / 3) * gp.variance * (1 + distance) * np.exp(-distance) * gp.alpha
        gradient = gp.scale * np.einsum("ij,ijk->ik", weights, differences) / gp.lengthscales ** 2
        return np.linalg.norm(gradient, axis=-1)

    dim = gp.X.shape[1]
    design = np.vstack((sobol_points(512, dim, seed), gp.X))
    norms = np.concatenate([gradient_norm(design[i:i+128]) for i in range(0, len(design), 128)])
    selected = int(norms.argmax())
    fit = minimize(lambda x: -gradient_norm(x)[0], design[selected], method="L-BFGS-B",
                   bounds=[(0, 1)] * dim, options={"maxiter": 75})
    return max(float(norms[selected]), -float(fit.fun), 1e-7 * gp.scale)


class LocalPenalty:
    def __init__(self, gp, best, pending, lipschitz):
        self.pending = np.asarray(pending)
        mean, variance = gp.predict(self.pending)
        self.radius = (mean - best) / lipschitz
        self.scale = np.sqrt(np.maximum(variance, 1e-12 * gp.scale ** 2)) / lipschitz

    def scores(self, points):
        z = (cdist(points, self.pending) - self.radius) / self.scale
        return log_ndtr(z).sum(axis=1)

    def value_and_gradient(self, x):
        delta = x - self.pending
        distance = np.linalg.norm(delta, axis=1)
        z = (distance - self.radius) / self.scale
        log_cdf = log_ndtr(z)
        slope = np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_cdf) / self.scale
        gradient = (slope / distance.clip(1e-12)) @ delta
        return float(log_cdf.sum()), gradient


def select_batch(gp, best, count, seed, key):
    """Grow a batch using a fixed completed-HF GP and log local penalties."""
    dim = gp.X.shape[1]
    lower, upper = np.zeros(dim), np.ones(dim)
    occupied = {key(point) for point in gp.X}
    lipschitz = lipschitz_estimate(gp, seed + 19)
    selected = []
    warnings = 0
    for offset in range(count):
        adjustment = LocalPenalty(gp, best, selected, lipschitz) if selected else None
        candidate, info = ei_point(gp, best, lower, upper, seed + offset, occupied,
                                   key=key, adjustment=adjustment)
        occupied.add(key(candidate))
        selected.append(candidate)
        warnings += sum(not start["success"] for start in info["solver_starts"])
    return np.asarray(selected), warnings

