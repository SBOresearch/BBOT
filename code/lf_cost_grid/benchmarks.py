"""Deterministic synthetic objectives and the calibrated LF information grid."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import spearmanr

from turbo_lf_core import sobol_points


CASES = {
    "Ackley-20": (20, -32.768, 32.768, 0.0),
    "Rastrigin-20": (20, -5.12, 5.12, 0.0),
}
R2_TARGETS = (.15, .25, .40, .50, .61, .70, .80, .85, .90, .96)
LEVELS = {f"R2-{target:.2f}": target for target in R2_TARGETS}
STRESS = dict.fromkeys(CASES, tuple(LEVELS))
REFERENCE_N = 2048
REFERENCE_SEED = 2401
VALIDATION_SEED = 2407


def hf(case, z):
    z = np.atleast_2d(z)
    _, lo, hi, _ = CASES[case]
    x = lo + (hi-lo)*z
    if case.startswith("Ackley-"):
        return 20 + np.e - 20*np.exp(-.2*np.sqrt(np.mean(x*x, axis=1))) - np.exp(
            np.mean(np.cos(2*np.pi*x), axis=1))
    return np.sum(x*x+10*(1-np.cos(2*np.pi*x)), axis=1)


def bias_shape(z):
    centered = np.atleast_2d(z)-.5
    weights = np.ones(centered.shape[1])
    weights[1::2] = -1
    scale = np.sqrt(centered.shape[1])
    u, v = centered.sum(axis=1)/scale, centered@weights/scale
    return np.sin(2*np.pi*u) + .5*np.cos(4*np.pi*v)


def lf(case, z, level, info):
    return hf(case, z) + info["hf_sd"]*info["amplitudes"][level]*bias_shape(z)


def pearson(hf_values, lf_values):
    return float(np.corrcoef(hf_values, lf_values)[0, 1])


def reference_info():
    """Fit lambda on one scrambled Sobol design and report independent R²."""
    records = {}
    for case, (dimension, _, _, _) in CASES.items():
        design = sobol_points(REFERENCE_N, dimension, REFERENCE_SEED)
        test = sobol_points(REFERENCE_N, dimension, VALIDATION_SEED)
        hf_fit, hf_test = hf(case, design), hf(case, test)
        scale = float(hf_fit.std())
        fit_bias, test_bias = scale*bias_shape(design), scale*bias_shape(test)
        amplitudes, validation = {}, {}
        for level, target in LEVELS.items():
            def mismatch(amplitude):
                return pearson(hf_fit, hf_fit + amplitude*fit_bias) - np.sqrt(target)

            # Solve on the positive-correlation branch so R² cannot hide a sign reversal.
            amplitude = float(brentq(mismatch, 0., 16.))
            lf_test = hf_test + amplitude*test_bias
            r = pearson(hf_test, lf_test)
            amplitudes[level] = amplitude
            validation[level] = dict(target_r2=target, bias_amplitude=amplitude,
                                     calibration_r2=pearson(hf_fit, hf_fit + amplitude*fit_bias)**2,
                                     validation_r2=r*r, validation_pearson=r,
                                     validation_spearman=float(spearmanr(hf_test, lf_test).statistic))
        records[case] = dict(hf_sd=scale, amplitudes=amplitudes, validation=validation)
    return records
