"""Matern-5/2 ARD alternative, same likelihood and solver as the RBF GP."""
import numpy as np
from scipy.linalg import cholesky,solve_triangular,cho_solve
from gp import GP


class MaternGP(GP):
    def kernel(self,X,Z):
        sq=((np.asarray(X)[:,None,:]-np.asarray(Z)[None,:,:])/self.lengthscales)**2
        a=np.sqrt(5*sq.sum(axis=2))
        return self.variance*(1+a+a*a/3)*np.exp(-a)

    def nll(self,theta):
        sq=((self.X[:,None,:]-self.X[None,:,:])/np.exp(theta[1:]))**2
        a=np.sqrt(5*sq.sum(axis=2));amp=np.exp(theta[0]);ex=amp*np.exp(-a)
        K=ex*(1+a+a*a/3);rd=self.relative_jitter*amp
        C=K+np.diag(self.noise+self.jitter+rd)
        if hasattr(self,'noise_offdiagonal'):C=C+self.noise_offdiagonal
        try:L=cholesky(C,lower=True,check_finite=False)
        except np.linalg.LinAlgError:return 1e50,np.zeros_like(theta)
        w=solve_triangular(L,self.y,lower=True,check_finite=False)
        alpha=solve_triangular(L.T,w,lower=False,check_finite=False)
        value=.5*w@w+np.log(np.diag(L)).sum()+.5*len(self.y)*np.log(2*np.pi)
        Q=cho_solve((L,True),np.eye(len(self.y)),check_finite=False)-np.outer(alpha,alpha)
        grad=np.r_[.5*(np.sum(Q*K)+rd*np.trace(Q)),.5*np.einsum('ij,ijk->k',Q*ex*(5/3)*(1+a),sq)]
        return float(value),grad

    def kernel_input_gradient(self,z):
        delta=self.X-z;sq=(delta/self.lengthscales)**2;a=np.sqrt(5*sq.sum(axis=1))
        return (self.variance*(5/3)*(1+a)*np.exp(-a))[:,None]*delta/self.lengthscales**2

    def prediction_gradient(self,z):
        k=self.kernel(self.X,np.atleast_2d(z))[:,0];v=solve_triangular(self.L,k,lower=True,check_finite=False)
        dk=self.kernel_input_gradient(z);dv=solve_triangular(self.L,dk,lower=True,check_finite=False)
        raw=self.variance-v@v;var=self.scale**2*max(raw,0.)
        dvar=-2*self.scale**2*(dv.T@v) if raw>0 else np.zeros_like(z)
        return self.mean+self.scale*k@self.alpha,var,self.scale*(dk.T@self.alpha),dvar
