"""Bounded optimization with explicit, auditable recovery of failed attempts."""
import numpy as np
from scipy.optimize import minimize


def projected_gradient(x, gradient, bounds):
    g=np.array(gradient,copy=True)
    for i,(lower,upper) in enumerate(bounds):
        if (x[i]<=lower+1e-8 and g[i]>0) or (x[i]>=upper-1e-8 and g[i]<0):
            g[i]=0.
    return float(np.max(np.abs(g)))


def bounded_solve(fun,start,bounds,maxiter,ftol=1e-9,gtol=1e-5):
    """Try L-BFGS-B, then derivative-free recovery and gradient polishing.

    A successful fallback does not erase the initial stop. Final candidate values
    are re-evaluated at res.x; res.fun can refer to a rejected line-search trial.
    Select the best converged endpoint, or explicitly mark an unresolved result.
    """
    attempts=[];candidates=[]
    start=np.clip(np.asarray(start,dtype=float),np.array(bounds)[:,0],np.array(bounds)[:,1])
    initial=float(fun(start)[0])
    def collect(res,method):
        value,gradient=fun(res.x)
        finite=bool(np.isfinite(value) and np.all(np.isfinite(gradient)))
        record={'method':method,'success':bool(res.success and finite),'status':int(res.status),
                'message':str(res.message),'iterations':int(res.nit),'evaluations':int(res.nfev),
                'value':float(value),'projected_gradient':projected_gradient(res.x,gradient,bounds)}
        attempts.append(record)
        if finite:candidates.append((float(value),res.x.copy(),len(attempts)-1))
        return record
    options={'maxiter':maxiter,'maxfun':max(4000,maxiter*40),'ftol':ftol,'gtol':gtol,'maxls':60,'maxcor':15}
    first=minimize(fun,start,method='L-BFGS-B',jac=True,bounds=bounds,options=options)
    status=collect(first,'L-BFGS-B')
    if not status['success']:
        retry_start=min([(initial,start,-1)]+candidates,key=lambda c:c[0])[1]
        fallback=minimize(lambda t:fun(t)[0],retry_start,method='Powell',bounds=bounds,
                          options={'maxiter':maxiter,'maxfev':max(6000,maxiter*40),'xtol':1e-6,'ftol':ftol})
        collect(fallback,'Powell recovery')
        # Powell can terminate by function tolerance with a useful gradient left.
        # Polish its endpoint; keep the converged recovery if polishing fails.
        polish=minimize(fun,fallback.x,method='L-BFGS-B',jac=True,bounds=bounds,options=options)
        collect(polish,'L-BFGS-B polish')
    converged=[c for c in candidates if attempts[c[2]]['success']]
    if converged:
        chosen=min(converged,key=lambda c:c[0])
    else:
        chosen=min([(initial,start,-1)]+candidates,key=lambda c:c[0])
    value,x,index=chosen
    info={'success':bool(converged),'initial_success':attempts[0]['success'],
          'recovered':not attempts[0]['success'] and bool(converged),
          'message':attempts[index]['message'] if index>=0 else 'No converged endpoint; initial retained',
          'iterations':sum(a['iterations'] for a in attempts),'nit':sum(a['iterations'] for a in attempts),
          'value':value,'initial_value':initial,'selected_attempt':index,'attempts':attempts,
          'projected_gradient':projected_gradient(x,fun(x)[1],bounds)}
    return x,value,info
