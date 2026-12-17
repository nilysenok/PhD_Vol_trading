"""One deterministic BFGS invocation; honest failures and original-coordinate check."""
import math
import numpy as np
from scipy.optimize import minimize
from .parameters import readonly
from .rts_gradient import evaluate
from .gradient import evaluate as original

FIELDS={'gtol','maxiter','xrtol','c1','c2','certificate_atol','certificate_rtol'}


def validate(options):
    if not isinstance(options,dict) or set(options)!=FIELDS:raise ValueError('A_EXPLICIT_OPTIMIZER_OPTIONS_REQUIRED')
    if any(isinstance(v,bool) for v in options.values()):raise ValueError('A_NUMERIC_OPTIONS_NOT_BOOLEAN')
    if not isinstance(options['maxiter'],int) or options['maxiter']<0:raise ValueError('A_MAXITER')
    if any(not math.isfinite(options[k]) for k in FIELDS-{'maxiter'}):raise ValueError('A_FINITE_OPTIONS')
    if options['gtol']<=0 or options['xrtol']<0 or min(options['certificate_atol'],options['certificate_rtol'])<0:
        raise ValueError('A_OPTION_DOMAIN')
    if not 0<options['c1']<options['c2']<1:raise ValueError('A_LINE_SEARCH_OPTIONS')


def once(start,free,reference,prepared,tau,options):
    validate(options);start=np.asarray(start,float);free=np.asarray(free,int)
    calls=0;last_accepted=start.copy();cached_theta=None;cached=None
    def objective(x):
        nonlocal calls,cached_theta,cached
        theta=start.copy();theta[free]=x
        if cached_theta is None or not np.array_equal(theta,cached_theta):
            calls+=1;cached=evaluate(theta,reference,prepared,tau);cached_theta=theta.copy()
        return cached['J'],cached['gradient'][free].copy()
    def accepted(x):
        nonlocal last_accepted
        last_accepted=start.copy();last_accepted[free]=x
    result=None;failure='';status='NOT_STARTED'
    try:
        objective(start[free])
        result=minimize(objective,start[free],method='BFGS',jac=True,callback=accepted,
            options={**{k:options[k] for k in ('gtol','maxiter','xrtol','c1','c2')},'norm':np.inf})
        theta=start.copy();theta[free]=result.x
        status=('CONVERGED' if result.success else 'MAXITER' if result.status==1 else
            'PRECISION_OR_LINE_SEARCH_FAILURE' if result.status==2 else 'OPTIMIZER_FAILURE')
    except (ArithmeticError,ValueError,np.linalg.LinAlgError,RuntimeWarning) as error:
        theta=last_accepted;status='NUMERICAL_FAILURE';failure=type(error).__name__
    m=prepared.names;nonzero=np.flatnonzero(theta[m:2*m]);sign_gauge=False
    if len(nonzero) and theta[m+nonzero[0]]<0:
        theta=theta.copy();theta[m:2*m]*=-1;sign_gauge=True
    try:
        fast=evaluate(theta,reference,prepared,tau);certificate=original(theta,reference,prepared,tau)
        error=float(abs(fast['gradient']-certificate['gradient']).max())
        equal=(abs(fast['J']-certificate['J'])<=options['certificate_atol']+options['certificate_rtol']*abs(certificate['J'])
            and np.allclose(fast['gradient'],certificate['gradient'],atol=options['certificate_atol'],rtol=options['certificate_rtol']))
        norm=float(abs(certificate['gradient'][free]).max());gradient_met=norm<=options['gtol']
        if not equal:status='ORIGINAL_CERTIFICATE_MISMATCH'
        elif status=='CONVERGED' and not gradient_met:status='ORIGINAL_GRADIENT_NOT_MET'
        return dict(status=status,passed=(status=='CONVERGED'),theta=readonly(theta),J=certificate['J'],
            gradient=certificate['gradient'],free_gradient_inf=norm,gradient_criterion_met=gradient_met,
            original_certificate_equal=bool(equal),rts_gradient_difference=error,objective_calls=calls,
            iterations=int(result.nit) if result is not None else None,scipy_status=int(result.status) if result is not None else None,
            failure_type=failure,sign_gauge_applied=sign_gauge,global_minimum_claimed=False,local_minimum_claimed=False)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError,RuntimeWarning) as error:
        return dict(status='CERTIFICATE_FAILURE',passed=False,theta=readonly(theta),J=None,
            failure_type=type(error).__name__,objective_calls=calls,global_minimum_claimed=False,local_minimum_claimed=False)
