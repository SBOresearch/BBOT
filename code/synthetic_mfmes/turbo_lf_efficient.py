"""Exact Matérn GP: reusable likelihood factorization, O(n²) workspace.

The objective and parameter bounds match turbo_lf_core.TurboGP. No sparse
approximation or change to the kernel is introduced.
"""
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from turbo_lf_core import TurboGP


class EfficientTurboGP(TurboGP):
    def __init__(self, X, y, theta=None, noise_start=1e-5, jitter=1e-8):
        super().__init__(X, y, theta=theta, jitter=jitter)
        self.noise_start=float(noise_start)
        self._fit_cache=None

    def _likelihood(self, pars, keep=False):
        pars=np.asarray(pars)
        theta=pars[:-1]; ell=np.exp(theta[1:]); amplitude=np.exp(theta[0])
        noise=float(np.exp(pars[-1])); n=len(self.X)
        a=cdist(self.X/ell,self.X/ell)
        a*=np.sqrt(5.)
        exponential=amplitude*np.exp(-a)
        K=exponential*(1+a+a*a/3)
        C=K.copy()
        C.flat[::n+1]+=noise+self.jitter
        try:
            L=cholesky(C,lower=True,check_finite=False)
        except np.linalg.LinAlgError:
            return 1e50,np.zeros_like(pars)
        whitened=solve_triangular(L,self.y,lower=True,check_finite=False)
        alpha=solve_triangular(L.T,whitened,lower=False,check_finite=False)
        value=.5*whitened@whitened+np.log(np.diag(L)).sum()+.5*n*np.log(2*np.pi)
        Q=cho_solve((L,True),np.eye(n),check_finite=False)-np.outer(alpha,alpha)
        grad=np.empty_like(pars)
        grad[0]=.5*np.sum(Q*K)
        grad[-1]=.5*noise*np.trace(Q)
        # One n-by-n workspace reused across dimensions, instead of n*n*d.
        weight=Q*exponential*(5./3.)*(1+a)
        delta=np.empty((n,n))
        for i in range(self.X.shape[1]):
            np.subtract(self.X[:,i,None],self.X[None,:,i],out=delta)
            delta/=ell[i]
            np.square(delta,out=delta)
            grad[i+1]=.5*np.einsum('ij,ij->',weight,delta)
        if keep:
            self._fit_cache=(pars.copy(),L,alpha)
        return float(value/n),grad/n

    def objective(self, pars):
        return self._likelihood(pars)

    def fit(self,maxiter=150):
        bounds=[(-5.,5.)]+[(np.log(.005),np.log(4.))]*self.X.shape[1]
        bounds += [(np.log(1e-8),np.log(1e-3))]
        starts=[np.r_[self.theta,np.log(np.clip(self.noise_start,1e-8,1e-3))],
                np.r_[0.,np.full(self.X.shape[1],np.log(.8)),np.log(1e-5)]]
        results=[]; self.fit_info=[]
        for start in starts:
            attempts=[]
            r=minimize(self.objective,start,jac=True,bounds=bounds,method='L-BFGS-B',
                       options={'maxiter':maxiter,'maxls':40,'ftol':1e-9,'gtol':1e-5})
            attempts.append({'success':bool(r.success),'iterations':int(r.nit),'evaluations':int(r.nfev)})
            if not r.success:
                r=minimize(self.objective,r.x,jac=True,bounds=bounds,method='L-BFGS-B',
                           options={'maxiter':2*maxiter,'maxls':60,'ftol':1e-9,'gtol':1e-5})
                attempts.append({'success':bool(r.success),'iterations':int(r.nit),'evaluations':int(r.nfev)})
            results.append(r)
            self.fit_info.append({'success':bool(r.success),'message':str(r.message),
                 'iterations':sum(a['iterations'] for a in attempts),'attempts':attempts,
                 'nll_per_point':float(r.fun),'start_parameters':start.tolist()})
        finite=[r for r in results if np.isfinite(r.fun) and r.fun<1e40]
        if not finite: raise RuntimeError('All GP fits failed')
        result=min([r for r in finite if r.success] or finite,key=lambda r:r.fun)
        self.theta=result.x[:-1].copy()
        self.learned_noise=float(np.exp(result.x[-1]))
        self.noise[:]=self.learned_noise
        # Single final likelihood evaluation supplies the factor and alpha;
        # no second factor() call at the identical final parameters.
        value,_=self._likelihood(result.x,keep=True)
        if self._fit_cache is None or not np.array_equal(self._fit_cache[0],result.x):
            raise RuntimeError('Missing valid final likelihood factorization')
        _,self.L,self.alpha=self._fit_cache
        self._fit_cache=None
        self.solution_info={'success':bool(result.success),'noise_standardized':self.learned_noise,
                            'nll_per_point':value,'gradient_workspace':'one n*n array'}
        return self
