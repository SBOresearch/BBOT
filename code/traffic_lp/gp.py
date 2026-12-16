"""Exact RBF-ARD GP with standardized outputs and incremental noisy updates."""
import copy
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import ndtr, erfcx
from solver_utils import bounded_solve


class GP:
    def __init__(self, X, y, theta=None, jitter=1e-8, relative_jitter=0.):
        self.X = np.array(X, dtype=float, copy=True)
        y = np.asarray(y, dtype=float)
        self.mean = float(y.mean())
        self.scale = max(float(y.std()), 1e-8)
        self.y = (y-self.mean)/self.scale
        self.jitter = jitter
        self.relative_jitter = relative_jitter
        self.noise = np.zeros(len(y))
        self.theta = np.array(theta, copy=True) if theta is not None else np.r_[0., np.full(self.X.shape[1], np.log(.3))]
        self.fit_info = []
        self.solution_info = {}

    @property
    def effective_jitter(self):
        return self.jitter+self.relative_jitter*self.variance

    @property
    def variance(self):
        return float(np.exp(self.theta[0]))

    @property
    def lengthscales(self):
        return np.exp(self.theta[1:])

    def kernel(self, X, Z):
        diff = (np.asarray(X)[:,None,:]-np.asarray(Z)[None,:,:])/self.lengthscales
        return self.variance*np.exp(-.5*np.sum(diff*diff,axis=2))

    def nll(self, theta):
        delta = self.X[:,None,:]-self.X[None,:,:]
        sq = (delta/np.exp(theta[1:]))**2
        K = np.exp(theta[0]-.5*sq.sum(axis=2))
        relative_diagonal=self.relative_jitter*np.exp(theta[0])
        C = K + np.diag(self.noise+self.jitter+relative_diagonal)
        if hasattr(self, 'noise_offdiagonal'):
            C = C + self.noise_offdiagonal
        try:
            L = cholesky(C, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e50, np.zeros_like(theta)
        whitened=solve_triangular(L,self.y,lower=True,check_finite=False)
        alpha = solve_triangular(L.T,whitened,lower=False,check_finite=False)
        value = .5*whitened@whitened + np.log(np.diag(L)).sum() + .5*len(self.y)*np.log(2*np.pi)
        # Dense inverse is used only for the marginal-likelihood derivative.
        Q = cho_solve((L,True), np.eye(len(self.y)), check_finite=False)-np.outer(alpha,alpha)
        grad = np.r_[.5*(np.sum(Q*K)+relative_diagonal*np.trace(Q)), .5*np.einsum('ij,ijk->k',Q*K,sq)]
        return float(value), grad

    def fit(self, maxiter=200):
        bounds = [(-5.,5.)]+[(np.log(.03),np.log(3.))]*self.X.shape[1]
        default = np.r_[0.,np.full(self.X.shape[1],np.log(.3))]
        starts = [self.theta, default] if not np.allclose(self.theta,default) else [default, np.r_[0.,np.full(self.X.shape[1],np.log(.8))]]
        candidates = []
        def normalized_nll(theta):
            value,grad=self.nll(theta)
            return value/len(self.y),grad/len(self.y)
        for start in starts:
            theta,value,info=bounded_solve(normalized_nll,start,bounds,maxiter,ftol=1e-9,gtol=1e-5)
            info['nll']=value*len(self.y)
            self.fit_info.append(info)
            candidates.append((value,theta,len(self.fit_info)-1))
        accepted=[c for c in candidates if self.fit_info[c[2]]['success']]
        chosen=min(accepted or candidates,key=lambda z:z[0])
        self.theta=chosen[1]
        self.factor()
        self.solution_info={'success':bool(accepted),'selected_start':chosen[2],
                            'effective_jitter_standardized':self.effective_jitter,
                            'projected_gradient_per_observation':self.fit_info[chosen[2]]['projected_gradient']}
        return self

    def factor(self):
        C = self.kernel(self.X,self.X)+np.diag(self.noise+self.effective_jitter)
        if hasattr(self, 'noise_offdiagonal'):
            C = C + self.noise_offdiagonal
        self.L = cholesky(C,lower=True,check_finite=False)
        self.alpha = cho_solve((self.L,True),self.y,check_finite=False)

    def predict_mean(self, points):
        """Return the latent posterior mean in original output units."""
        kernel = self.kernel(self.X, np.atleast_2d(points))
        return self.mean + self.scale * (kernel.T @ self.alpha)

    def predict(self, Z):
        Z = np.atleast_2d(Z)
        k = self.kernel(self.X,Z)
        v = solve_triangular(self.L,k,lower=True,check_finite=False)
        mu = self.mean+self.scale*(k.T@self.alpha)
        var = self.scale**2*np.maximum(self.variance-np.sum(v*v,axis=0),0.)
        return mu,var

    def prediction_gradient(self, z):
        k = self.kernel(self.X,np.atleast_2d(z))[:,0]
        v = solve_triangular(self.L,k,lower=True,check_finite=False)
        dk = k[:,None]*(self.X-z)/self.lengthscales**2
        dv = solve_triangular(self.L,dk,lower=True,check_finite=False)
        mu = self.mean+self.scale*(k@self.alpha)
        raw_variance=self.variance-v@v
        var = self.scale**2*max(raw_variance,0.)
        dvar=-2*self.scale**2*(dv.T@v) if raw_variance>0 else np.zeros_like(z)
        return mu,var,self.scale*(dk.T@self.alpha),dvar

    def temporary_copy(self):
        return copy.deepcopy(self)

    def posterior_covariance(self, X, Z):
        """Latent posterior cross-covariance in original output units."""
        X, Z = np.atleast_2d(X), np.atleast_2d(Z)
        vx = solve_triangular(self.L,self.kernel(self.X,X),lower=True,check_finite=False)
        vz = solve_triangular(self.L,self.kernel(self.X,Z),lower=True,check_finite=False)
        return self.scale**2*(self.kernel(X,Z)-vx.T@vz)

    def append(self, x, y_raw, noise_raw, noise_cross_raw=None):
        """Append an observation, optionally correlated with earlier noise.

        noise_cross_raw includes every existing training point, in raw output
        squared units. Cross-covariance with completed deterministic HF is zero.
        The caller supplies a valid positive-semidefinite noise covariance.
        """
        if noise_raw < 0:
            raise ValueError('Negative observation variance')
        x = np.asarray(x)
        noise = float(noise_raw)/self.scale**2
        k = self.kernel(self.X,x[None,:])[:,0]
        cross = None
        if noise_cross_raw is not None:
            cross = np.asarray(noise_cross_raw,dtype=float)/self.scale**2
            if cross.shape != (len(self.X),) or not np.all(np.isfinite(cross)):
                raise ValueError('Invalid observation-noise cross-covariance')
            k = k + cross
        v = solve_triangular(self.L,k,lower=True,check_finite=False)
        schur = self.variance+noise+self.effective_jitter-v@v
        if schur <= 0:
            raise ArithmeticError('Nonpositive Cholesky extension')
        n = len(self.X)
        L = np.zeros((n+1,n+1));L[:n,:n]=self.L;L[n,:n]=v;L[n,n]=np.sqrt(schur)
        if cross is not None or hasattr(self, 'noise_offdiagonal'):
            off = np.zeros((n+1,n+1))
            if hasattr(self, 'noise_offdiagonal'):
                off[:n,:n] = self.noise_offdiagonal
            if cross is not None:
                off[:n,n] = cross;off[n,:n] = cross
            self.noise_offdiagonal = off
        self.X = np.vstack([self.X,x]);self.y = np.r_[self.y,(y_raw-self.mean)/self.scale]
        self.noise = np.r_[self.noise,noise];self.L=L
        self.alpha = cho_solve((L,True),self.y,check_finite=False)


def expected_improvement(mean,variance,best):
    sd = np.sqrt(np.maximum(variance,0.))
    margin = best-mean
    z = margin/np.maximum(sd,1e-15)
    return np.maximum(margin*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi),0.)


def negative_ei_gradient(x,gp,best):
    mu,var,dmu,dvar = gp.prediction_gradient(x)
    sd = np.sqrt(max(var,1e-30));z=(best-mu)/sd
    phi=np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    ei=(best-mu)*ndtr(z)+sd*phi
    grad=-ndtr(z)*dmu+phi*dvar/(2*sd)
    return -float(ei)/gp.scale,-grad/gp.scale


def log_ei_terms(z):
    """log(phi(z)+z*Phi(z)), Phi/h, phi/h; avoid tail cancellation.

    For negative z, use the scaled complementary error function; for z<-20,
    use the normal-tail asymptotic expansion through t^-16. No EI clipping or
    positive-part smoothing changes the acquisition criterion.
    """
    z=np.asarray(z,dtype=float)
    logh=np.empty_like(z);cdf_ratio=np.empty_like(z);pdf_ratio=np.empty_like(z)
    regular=z>=-1.
    x=z[regular];phi=np.exp(-.5*x*x)/np.sqrt(2*np.pi);cdf=ndtr(x);h=phi+x*cdf
    logh[regular]=np.log(h);cdf_ratio[regular]=cdf/h;pdf_ratio[regular]=phi/h
    negative=~regular;t=-z[negative]
    mills=np.sqrt(np.pi/2)*erfcx(t/np.sqrt(2))
    d=1-t*mills
    far=t>20
    u=1/t[far]**2
    # D=1-t*Mills(t)=t^-2(1-3/t^2+15/t^4-105/t^6+...).
    coeff=[1.,-3.,15.,-105.,945.,-10395.,135135.,-2027025.,34459425.]
    series=np.polynomial.polynomial.polyval(u,coeff)
    d[far]=u*series
    logh[negative]=-.5*t*t-.5*np.log(2*np.pi)+np.log(d)
    cdf_ratio[negative]=mills/d;pdf_ratio[negative]=1/d
    return logh,cdf_ratio,pdf_ratio


def log_expected_improvement(mean,variance,best,variance_floor=1e-30):
    sd=np.sqrt(np.maximum(variance,variance_floor))
    logh,_,_=log_ei_terms((best-mean)/sd)
    return np.log(sd)+logh


def negative_log_ei_gradient(x,gp,best):
    mu,var,dmu,dvar=gp.prediction_gradient(x)
    floor=1e-12*gp.scale**2
    if var<floor:
        var=floor;dvar=np.zeros_like(dvar)
    sd=np.sqrt(var)
    logh,a,b=log_ei_terms(np.array([(best-mu)/sd]))
    value=-(np.log(sd/gp.scale)+logh[0])
    gradient=a[0]*dmu/sd-b[0]*dvar/(2*var)
    return float(value),gradient
