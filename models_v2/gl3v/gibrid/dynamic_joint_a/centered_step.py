"""One precision-triggered centered BFGS refinement, same J and total budget."""
import math
import numpy as np
from scipy.optimize import minimize
from .adjoint_optimizer_step import once as absolute_once
from .optimizer_step import validate
from .parameters import readonly
from .innovation_adjoint import evaluate
from .gradient import evaluate as original
from .objective_delta import anchor,difference


def eligible(result):
    return (result.get('status')=='PRECISION_OR_LINE_SEARCH_FAILURE' and result.get('scipy_status')==2
        and result.get('original_certificate_equal') is True and result.get('J') is not None
        and np.isfinite(result['J']) and np.isfinite(result['theta']).all() and np.isfinite(result['gradient']).all())


def refine(previous,free,reference,prepared,tau,options):
    start=np.asarray(previous['theta'],float);free=np.asarray(free,int)
    used=int(previous['iterations']);remaining=options['maxiter']-used
    if remaining<=0:return dict(previous,refinement_status='NO_REMAINING_BUDGET',total_iterations=used)
    base=anchor(start,reference,prepared,tau);offset=[];accepted_theta=start.copy();calls=0
    def objective(x):
        nonlocal calls
        theta=start.copy();theta[free]=x;calls+=1
        value=math.fsum([*offset,difference(theta,base)])
        result=evaluate(theta,reference,prepared,tau)
        return value,result['gradient'][free].copy()
    def accepted(x):
        nonlocal base,accepted_theta
        theta=start.copy();theta[free]=x
        offset.append(difference(theta,base));base=anchor(theta,reference,prepared,tau);accepted_theta=theta
    result=None;failure=''
    try:
        result=minimize(objective,start[free],method='BFGS',jac=True,callback=accepted,
            options={**{k:options[k] for k in ('gtol','xrtol','c1','c2')},'maxiter':remaining,'norm':np.inf})
        theta=start.copy();theta[free]=result.x
        status='CONVERGED' if result.success else 'MAXITER' if result.status==1 else 'CENTERED_LINE_SEARCH_FAILURE'
    except (ArithmeticError,ValueError,np.linalg.LinAlgError,RuntimeWarning) as error:
        theta=accepted_theta;status='CENTERED_NUMERICAL_FAILURE';failure=type(error).__name__
    m=prepared.names;nonzero=np.flatnonzero(theta[m:2*m]);sign=False
    if len(nonzero) and theta[m+nonzero[0]]<0:theta=theta.copy();theta[m:2*m]*=-1;sign=True
    try:
        fast=evaluate(theta,reference,prepared,tau);cert=original(theta,reference,prepared,tau)
        equal=(abs(fast['J']-cert['J'])<=options['certificate_atol']+options['certificate_rtol']*abs(cert['J'])
            and np.allclose(fast['gradient'],cert['gradient'],atol=options['certificate_atol'],rtol=options['certificate_rtol']))
        norm=float(abs(cert['gradient'][free]).max());gradient_met=norm<=options['gtol']
        if not equal:status='ORIGINAL_CERTIFICATE_MISMATCH'
        elif status=='CONVERGED' and not gradient_met:status='ORIGINAL_GRADIENT_NOT_MET'
        iterations=int(result.nit) if result is not None else 0
        return dict(status=status,passed=(status=='CONVERGED'),theta=readonly(theta),J=cert['J'],gradient=cert['gradient'],
            free_gradient_inf=norm,gradient_criterion_met=gradient_met,original_certificate_equal=bool(equal),
            rts_gradient_difference=float(abs(fast['gradient']-cert['gradient']).max()),objective_calls=previous['objective_calls']+calls,
            iterations=used+iterations,scipy_status=int(result.status) if result is not None else None,
            original_stage=previous,refinement_status=status,refinement_iterations=iterations,remaining_budget_at_start=remaining,
            total_iterations=used+iterations,failure_type=failure,sign_gauge_applied=sign,
            global_minimum_claimed=False,local_minimum_claimed=False,objective_unchanged=True)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError,RuntimeWarning) as error:
        return dict(previous,status='CENTERED_CERTIFICATE_FAILURE',passed=False,refinement_failure=type(error).__name__,original_stage=previous)


def once(start,free,reference,prepared,tau,options,resume=None):
    validate(options)
    result=absolute_once(start,free,reference,prepared,tau,options) if resume is None else dict(resume)
    if not eligible(result):return result
    return refine(result,free,reference,prepared,tau,options)
