"""NumPy/SciPy TuRBO-1 mechanics and matched sequential EI batch controls.

Independent implementation, not a bitwise reproduction of BO4Mob/BoTorch.
All variants use the same Matérn-5/2 ARD GP and learned small noise.
"""
import math
from dataclasses import dataclass
from functools import partial
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.stats import qmc

from matern_gp import MaternGP
from gp import log_expected_improvement, negative_log_ei_gradient


class TurboGP(MaternGP):
    def kernel(self, X, Z):
        a = np.sqrt(5.0) * cdist(np.atleast_2d(X)/self.lengthscales,
                                 np.atleast_2d(Z)/self.lengthscales)
        return self.variance * (1+a+a*a/3) * np.exp(-a)

    def objective(self, pars):
        theta, noise = pars[:-1], np.exp(pars[-1])
        self.noise[:] = noise
        value, grad = super().nll(theta)
        if value >= 1e49:
            return value, np.zeros_like(pars)
        old = self.theta
        self.theta = theta
        K = self.kernel(self.X, self.X)
        self.theta = old
        L = cholesky(K + np.eye(len(K))*(noise+self.jitter), lower=True)
        alpha = cho_solve((L, True), self.y)
        Q = cho_solve((L, True), np.eye(len(K))) - np.outer(alpha, alpha)
        return value/len(K), np.r_[grad, .5*noise*np.trace(Q)]/len(K)

    def fit(self, maxiter=150):
        bounds = [(-5,5)] + [(np.log(.005),np.log(4))]*self.X.shape[1]
        bounds += [(np.log(1e-8),np.log(1e-3))]
        starts = [np.r_[self.theta, np.log(1e-5)],
                  np.r_[0., np.full(self.X.shape[1],np.log(.8)),np.log(1e-5)]]
        results=[]
        self.fit_info=[]
        for start in starts:
            r=minimize(self.objective,start,jac=True,bounds=bounds,method='L-BFGS-B',
                       options={'maxiter':maxiter,'maxls':40,'ftol':1e-9,'gtol':1e-5})
            if not r.success:
                r=minimize(self.objective,r.x,jac=True,bounds=bounds,method='L-BFGS-B',
                           options={'maxiter':2*maxiter,'maxls':60,'ftol':1e-9,'gtol':1e-5})
            results.append(r)
            self.fit_info.append({'success':bool(r.success),'message':str(r.message),
                                  'iterations':int(r.nit),'nll_per_point':float(r.fun)})
        finite=[r for r in results if np.isfinite(r.fun) and r.fun<1e40]
        if not finite:
            raise RuntimeError('All GP fits failed')
        r=min([r for r in finite if r.success] or finite,key=lambda r:r.fun)
        self.theta=r.x[:-1].copy()
        self.learned_noise=float(np.exp(r.x[-1]))
        self.noise[:]=self.learned_noise
        self.factor()
        self.solution_info={'success':bool(r.success),'noise_standardized':self.learned_noise}
        return self


@dataclass
class TrustRegion:
    dim: int
    q: int
    length: float = .8
    successes: int = 0
    failures: int = 0

    def update(self, previous_best, new_values):
        if min(new_values) < previous_best-1e-3*abs(previous_best):
            self.successes+=1
            self.failures=0
        else:
            self.successes=0
            self.failures+=1
        if self.successes>=3:
            self.length=min(1.6,2*self.length)
            self.successes=0
        if self.failures>=math.ceil(max(4/self.q,self.dim/self.q)):
            self.length/=2
            self.failures=0

    @property
    def restart(self):
        return self.length < .5**7


def tr_bounds(gp, X, Y, state):
    center=X[np.argmin(Y)]
    weights=gp.lengthscales/np.exp(np.log(gp.lengthscales).mean())
    return np.maximum(0,center-state.length*weights/2),np.minimum(1,center+state.length*weights/2)


def od_key(x):
    return tuple(np.round(1+1999*np.asarray(x),1))


def unique_rows(X, used, key=od_key):
    out=[]
    seen=set(used)
    for x in X:
        value=key(x)
        if value not in seen:
            out.append(x)
            seen.add(value)
    return np.asarray(out)


def sobol_points(n,d,seed):
    return qmc.Sobol(d,scramble=True,seed=int(seed)).random_base2(int(np.ceil(np.log2(n))))[:n]


def ts_batch(gp, X, Y, state, size, seed, used=None, n_candidates=None, archive=None, duplicate_tol=1e-6, key=od_key):
    lo,hi=tr_bounds(gp,X,Y,state)
    center=X[np.argmin(Y)]
    count=n_candidates or min(5000,max(2000,200*X.shape[1]))
    rng=np.random.default_rng(seed)
    Z=lo+(hi-lo)*sobol_points(count,X.shape[1],seed)
    mask=rng.random(Z.shape)<min(20/X.shape[1],1)
    empty=np.where(~mask.any(axis=1))[0]
    mask[empty,rng.integers(0,X.shape[1],size=len(empty))]=True
    Z=np.where(mask,Z,center)
    if archive is None:
        Z=unique_rows(Z,used,key)
    else:
        Z=Z[cdist(Z,archive).min(axis=1)>duplicate_tol]
    if len(Z)<size:
        raise RuntimeError('Insufficient distinct TS candidates')
    # Joint posterior sampling; independent marginal draws would not be TS.
    K=gp.kernel(gp.X,Z)
    v=solve_triangular(gp.L,K,lower=True,check_finite=False)
    cov=gp.kernel(Z,Z)-v.T@v
    cov=(cov+cov.T)/2
    nugget=1e-10*max(1,gp.variance)
    for attempt in range(7):
        try:
            L=cholesky(cov+np.eye(len(Z))*nugget,lower=True,check_finite=False)
            break
        except np.linalg.LinAlgError:
            nugget*=10
    else:
        raise RuntimeError('Joint TS posterior factorization failed')
    samples=(K.T@gp.alpha)[:,None]+L@rng.standard_normal((len(Z),size))
    selected=[]
    for j in range(size):
        k=int(np.argmin(samples[:,j]))
        if not np.isfinite(samples[k,j]):
            raise RuntimeError('Insufficient distinct TS selections')
        selected.append(Z[k])
        if archive is None:
            samples[k,:]=np.inf
        else:
            samples[np.linalg.norm(Z-Z[k],axis=1)<=duplicate_tol,:]=np.inf
    return np.asarray(selected),{'candidate_count':len(Z),'sampling_jitter_standardized':nugget}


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

def ei_point(gp, best, lo, hi, seed, used, restarts=10, key=od_key, pending=None, adjustment=None):
    Z=unique_rows(lo+(hi-lo)*sobol_points(512,len(lo),seed),used,key)
    if not len(Z):
        raise RuntimeError('No distinct EI candidates')
    mu,var=gp.predict(Z)
    scores=log_expected_improvement(mu,var,best)
    objective = negative_log_ei_gradient
    if pending is not None:
        pending = np.atleast_2d(pending)
        lengths = gp.lengthscales
        half_sq = 0.5 * cdist(Z / lengths, pending / lengths, metric="sqeuclidean")
        scores += pei_log_factors(half_sq).sum(axis=1)
        objective = partial(negative_penalized_logei, pending=pending, lengths=lengths)
    if adjustment is not None:
        scores += adjustment.scores(Z)

        def objective(x, model, incumbent):
            value, gradient = negative_log_ei_gradient(x, model, incumbent)
            penalty, derivative = adjustment.value_and_gradient(x)
            return value - penalty, gradient - derivative

    order=np.argsort(scores)[::-1]
    options=[(float(scores[order[0]]),Z[order[0]])]
    info=[]
    for k in order[:restarts]:
        r=minimize(objective,Z[k],args=(gp,best),jac=True,
                   method='L-BFGS-B',bounds=list(zip(lo,hi)),
                   options={'maxiter':100,'maxls':40,'ftol':1e-9,'gtol':1e-5})
        if not r.success:
            r=minimize(objective,r.x,args=(gp,best),jac=True,
                       method='L-BFGS-B',bounds=list(zip(lo,hi)),
                       options={'maxiter':200,'maxls':60,'ftol':1e-9,'gtol':1e-5})
        info.append({'success':bool(r.success),'message':str(r.message)})
        if np.isfinite(r.fun) and key(r.x) not in used:
            score=float(log_expected_improvement(*gp.predict(r.x),best)[0])
            if pending is not None:
                score += pei_log_penalty_gradient(r.x, pending, lengths)[0]
            if adjustment is not None:
                score += float(adjustment.scores(r.x[None, :])[0])
            options.append((score,r.x.copy()))
    value,point=max(options,key=lambda pair:pair[0])
    return point,{'log_score':value,'solver_starts':info}
