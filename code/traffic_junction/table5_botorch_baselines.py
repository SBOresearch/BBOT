"""BoTorch acquisitions for the synthetic comparisons."""
from contextlib import nullcontext
import warnings

import numpy as np
import pyro
import torch
from gpytorch import settings
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

from botorch.acquisition import qExpectedImprovement
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.exceptions.warnings import BotorchTensorDimensionWarning, InputDataWarning, OptimizationWarning
from botorch.fit import fit_fully_bayesian_model_nuts
from botorch.models import SaasFullyBayesianSingleTaskGP, SingleTaskGP, SingleTaskMultiFidelityGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.optim.fit import fit_gpytorch_mll_scipy
from botorch.sampling.normal import SobolQMCNormalSampler

from turbo_lf_core import sobol_points


torch.set_num_threads(1)
torch.set_num_interop_threads(1)
warnings.filterwarnings("ignore", category=BotorchTensorDimensionWarning)


def tensor(values):
    return torch.as_tensor(values, dtype=torch.double)


def joint_logei_batch(gp, count, seed, key):
    """Optimize qLogEI over all batch coordinates at once."""
    train = tensor(gp.X)
    values = -tensor(gp.y)[:, None]
    dimension = train.shape[-1]
    with settings.min_fixed_noise(double_value=1e-10), warnings.catch_warnings():
        # Match the pilot GP's population standardization and learned noise exactly.
        warnings.simplefilter("ignore", InputDataWarning)
        model = SingleTaskGP(
            train, values,
            train_Yvar=torch.full_like(values, gp.learned_noise + gp.jitter),
            covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=dimension)).double(),
        ).double()
    model.mean_module.constant = 0.0
    model.covar_module.outputscale = gp.variance
    model.covar_module.base_kernel.lengthscale = tensor(gp.lengthscales)
    model.eval()
    model.requires_grad_(False)
    acquisition = qLogExpectedImprovement(
        model=model, best_f=values.max(),
        sampler=SobolQMCNormalSampler(torch.Size([64]), seed=seed),
    )
    return optimize_joint_batch(acquisition, gp.X, count, seed, "qLogEI", key)


def saasbo_batch(points, responses, count, seed, fit_settings, key):
    pyro.set_rng_seed(seed)
    train, values = tensor(points), -tensor(responses)[:, None]
    model = SaasFullyBayesianSingleTaskGP(train, values, outcome_transform=Standardize(m=1))
    fit_fully_bayesian_model_nuts(model, disable_progbar=True, **fit_settings)
    model.eval()
    model.requires_grad_(False)
    acquisition = qExpectedImprovement(
        model=model, best_f=values.max(),
        sampler=SobolQMCNormalSampler(torch.Size([64]), seed=seed),
    )
    return optimize_joint_batch(acquisition, points, count, seed, "SAASBO qEI", key)


def optimize_joint_batch(acquisition, archive, count, seed, label, key):
    dimension = archive.shape[1]
    raw = sobol_points(128, count * dimension, seed).reshape(-1, count, dimension)
    with torch.no_grad():
        scores = acquisition(tensor(raw)).numpy()
    top = np.argsort(scores)[-5:]
    bounds = torch.stack((torch.zeros(dimension, dtype=torch.double), torch.ones(dimension, dtype=torch.double)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", OptimizationWarning)
        candidates, result_scores = optimize_acqf(
            acquisition, bounds, q=count, num_restarts=len(top), raw_samples=None,
            batch_initial_conditions=tensor(raw[top]), options={"maxiter": 50, "batch_limit": 5},
            sequential=False, return_best_only=False, retry_on_optimization_warning=False,
        )
    candidates = np.concatenate((candidates.detach().numpy(), raw[top]), axis=0)
    scores = np.r_[result_scores.detach().numpy(), scores[top]]
    used = {key(x) for x in archive}
    for i in np.argsort(scores)[::-1]:
        points = candidates[i]
        candidate_keys = {key(x) for x in points}
        if np.isfinite(scores[i]) and len(candidate_keys) == count and candidate_keys.isdisjoint(used):
            return points, sum(isinstance(w.message, OptimizationWarning) for w in caught)
    raise RuntimeError(f"{label} produced no distinct admissible batch")


def stacked_inputs(state):
    return np.vstack((append_fidelity(state.X, 1), append_fidelity(state.X_low, 0)))


def append_fidelity(points, fidelity):
    return np.column_stack((points, np.full(len(points), fidelity)))


def entropy_model(state, full_fit_limit=None, fit_size=1024):
    train = tensor(stacked_inputs(state))
    raw = np.r_[state.Y, state.Y_low]
    values = -(raw - raw.mean()) / max(float(raw.std(ddof=1)), 1e-10)
    observed = tensor(values)[:, None]
    def create_gp(inputs, targets):
        return SingleTaskMultiFidelityGP(
            inputs, targets, train_Yvar=torch.full_like(targets, 1e-5),
            data_fidelities=[train.shape[-1] - 1], nu=2.5,
        ).double()

    def restore(gp, parameters):
        with torch.no_grad():
            for name, param in gp.named_parameters():
                param.copy_(tensor(parameters[name]))

    gp = create_gp(train, observed)
    history = state.mf_hyperparameters
    if history is not None:
        restore(gp, history["parameters"])
    if history is None or len(train) - history["fit_completed"] >= 32:
        fitting_gp = gp
        if full_fit_limit is not None and len(train) > full_fit_limit:
            # Keep every HF observation and thin LF evenly across evaluation order.
            n_high = len(state.Y)
            lf_indices = np.linspace(n_high, len(train) - 1, fit_size - n_high, dtype=int)
            indices = np.r_[np.arange(n_high), lf_indices]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InputDataWarning)
                fitting_gp = create_gp(train[indices], observed[indices])
            if history is not None:
                restore(fitting_gp, history["parameters"])
        mll = ExactMarginalLogLikelihood(fitting_gp.likelihood, fitting_gp)
        linear_algebra = (
            settings.fast_computations(covar_root_decomposition=False, log_prob=False, solves=False)
            if full_fit_limit is not None and len(train) > 800 else nullcontext()
        )
        with linear_algebra:
            fit = fit_gpytorch_mll_scipy(mll, options={"maxiter": 30, "ftol": 1e-7})
        if not np.isfinite(fit.fval):
            raise RuntimeError("MF-MES GP fit did not produce a finite likelihood")
        state.solver_warnings += int("SUCCESS" not in str(fit.status))
        parameters = {name: param.detach().tolist() for name, param in fitting_gp.named_parameters()}
        state.mf_hyperparameters = {
            "fit_completed": len(train),
            "parameters": parameters,
        }
        if fitting_gp is not gp:
            restore(gp, parameters)
    gp.eval()
    gp.requires_grad_(False)
    return gp


def eligible_pool(state, seed):
    dimension = state.X.shape[1]
    best = state.X[state.Y.argmin()]
    design = sobol_points(128, dimension, seed)
    # Keep global coverage and consider the neighborhoods of good HF and LF inputs.
    offsets = 2 * sobol_points(64, dimension, seed + 1) - 1
    local = np.clip(best + offsets * np.repeat([0.05, 0.15], 32)[:, None], 0, 1)
    low_best = state.X_low[np.argsort(state.Y_low)[:16]]
    return np.unique(np.vstack([design, local, low_best]), axis=0)

