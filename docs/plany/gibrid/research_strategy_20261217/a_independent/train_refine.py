"""One declared scipy2-triggered centered BFGS correction, independently coded."""
import math
import numpy as np
from scipy.optimize import minimize
from .train_filter import evaluate
from .train_delta import Anchor


def refine(original,free,location,batches,tau,options):
    remaining=options['maxiter']-original['iterations']
    if remaining<=0:return original
    initial=original['theta'].copy();anchor=Anchor(initial,location,batches,tau)
    offsets=[];accepted=initial.copy();calls=0;result=None;cache=None;value=None
    def objective(x):
        nonlocal calls,cache,value
        theta=initial.copy();theta[free]=x
        if cache is None or not np.array_equal(theta,cache):
            calls+=1;absolute=evaluate(theta,location,batches,tau)
            value=(math.fsum(offsets)+anchor.difference(theta),absolute['gradient'][free].copy())
            cache=theta.copy()
        return value[0],value[1].copy()
    def update(x):
        nonlocal accepted,anchor,cache,value
        accepted=initial.copy();accepted[free]=x
        offsets.append(anchor.difference(accepted));anchor=Anchor(accepted,location,batches,tau)
        cache=None;value=None
    try:
        objective(initial[free])
        result=minimize(objective,initial[free],method='BFGS',jac=True,callback=update,
                        options={**{k:options[k] for k in ('gtol','xrtol','c1','c2')},'maxiter':remaining,'norm':np.inf})
        theta=initial.copy();theta[free]=result.x
        status='CONVERGED' if result.success else 'MAXITER' if result.status==1 else 'PRECISION_OR_LINE_SEARCH_FAILURE'
    except (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError):
        theta=accepted;status='NUMERICAL_FAILURE'
    n=len(location);nonzero=np.flatnonzero(theta[n:2*n])
    if len(nonzero) and theta[n+nonzero[0]]<0:theta[n:2*n]*=-1
    try:
        final=evaluate(theta,location,batches,tau);norm=float(max(abs(final['gradient'][free])))
        from .train_complex import certificate
        check=certificate(theta,location,batches,tau)
        equal=(np.isclose(final['J'],check['J'],atol=options['certificate_atol'],rtol=options['certificate_rtol'])
               and np.allclose(final['gradient'],check['gradient'],atol=options['certificate_atol'],rtol=options['certificate_rtol']))
        if not equal:status='ORIGINAL_CERTIFICATE_MISMATCH'
        if status=='CONVERGED' and norm>options['gtol']:status='ORIGINAL_GRADIENT_NOT_MET'
        return dict(status=status,passed=status=='CONVERGED',theta=theta,J=final['J'],gradient=final['gradient'],
                    free_gradient_inf=norm,iterations=original['iterations']+(int(result.nit) if result is not None else 0),
                    original_phase=original,centered_iterations=int(result.nit) if result is not None else None,
                    objective_calls=original['objective_calls']+calls,refinement_count=1,
                    original_certificate_equal=bool(equal),
                    scipy_status=int(result.status) if result is not None else None,
                    global_minimum_claimed=False,local_minimum_claimed=False)
    except (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError):
        return dict(status='CERTIFICATE_FAILURE',passed=False,theta=theta,J=None,original_phase=original,
                    refinement_count=1,objective_calls=original['objective_calls']+calls)
