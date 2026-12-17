"""Own deterministic D/full training procedure. No production math imports."""
import math
import numpy as np
from scipy.optimize import minimize
from .train_filter import evaluate
from .solver_reference import spectral

FIELDS={'gtol','maxiter','xrtol','c1','c2','certificate_atol','certificate_rtol'}


def validate(tau,options):
    if isinstance(tau,bool) or not math.isfinite(tau) or tau<=0:raise ValueError('independent tau')
    if set(options)!=FIELDS or any(isinstance(v,bool) for v in options.values()):raise ValueError('independent explicit options')
    if not isinstance(options['maxiter'],int) or options['maxiter']<0:raise ValueError('independent iteration cap')
    if not all(math.isfinite(v) for v in options.values()):raise ValueError('independent finite options')
    if options['gtol']<=0 or options['xrtol']<0 or min(options['certificate_atol'],options['certificate_rtol'])<0:
        raise ValueError('independent tolerance domain')
    if not 0<options['c1']<options['c2']<1:raise ValueError('independent Wolfe options')


def once(initial,free,location,batches,tau,options):
    accepted=initial.copy();cache=None;value=None;calls=0;result=None;status='NOT_STARTED'
    def objective(x):
        nonlocal cache,value,calls
        theta=initial.copy();theta[free]=x
        if cache is None or not np.array_equal(theta,cache):
            calls+=1;value=evaluate(theta,location,batches,tau);cache=theta.copy()
        return value['J'],value['gradient'][free].copy()
    def update(x):
        nonlocal accepted
        accepted=initial.copy();accepted[free]=x
    try:
        objective(initial[free])
        result=minimize(objective,initial[free],method='BFGS',jac=True,callback=update,
                        options={**{k:options[k] for k in ('gtol','maxiter','xrtol','c1','c2')},'norm':np.inf})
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
                    free_gradient_inf=norm,iterations=int(result.nit) if result is not None else None,
                    scipy_status=int(result.status) if result is not None else None,
                    original_certificate_equal=bool(equal),objective_calls=calls,
                    global_minimum_claimed=False,local_minimum_claimed=False)
    except (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError):
        return dict(status='CERTIFICATE_FAILURE',passed=False,theta=theta,J=None,objective_calls=calls)


def fit(batches,location,domain_start,cut,tau,options,emit=None):
    validate(tau,options);n=len(location);dim=4*n+1+n*(n+1)//2
    if domain_start>=cut or not batches or not np.isfinite(location).all():raise ValueError('independent past domain/location')
    if any(not domain_start<=day<cut for day,_,_ in batches):raise ValueError('independent future/outside batch')
    if any(batches[i][0]>=batches[i+1][0] for i in range(len(batches)-1)):raise ValueError('independent batch order')
    mode=np.zeros(dim);free=np.r_[np.arange(n),np.arange(2*n+1,dim)]
    def branch(initial,coordinates):
        result=once(initial,coordinates,location,batches,tau,options)
        if (result['status']=='PRECISION_OR_LINE_SEARCH_FAILURE' and result.get('scipy_status')==2
                and result.get('original_certificate_equal') and np.isfinite(result['theta']).all()):
            from .train_refine import refine
            result=refine(result,coordinates,location,batches,tau,options)
        return result
    diagonal=branch(mode,free)
    if emit is not None:emit('diagonal',diagonal)
    if not diagonal['passed']:return dict(status='DIAGONAL_FAILED',passed=False,diagonal=diagonal,full=None)
    logs=np.zeros((cut-domain_start,n));known=np.zeros_like(logs,bool)
    for day,ids,row in batches:logs[day-domain_start,ids]=row;known[day-domain_start,ids]=True
    loading,kappa,_,_=spectral(logs,known,location)
    initial=diagonal['theta'].copy();initial[n:2*n]=loading;initial[2*n]=kappa
    full=branch(initial,np.arange(dim))
    if emit is not None:emit('full',full)
    selected='FULL' if full['J'] is not None and full['J']<diagonal['J'] else 'DIAGONAL'
    return dict(status='COMPLETED' if full['passed'] else 'FULL_FAILED',passed=full['passed'],
                diagonal=diagonal,full=full,selected=selected,selected_theta=(full if selected=='FULL' else diagonal)['theta'],
                selected_point_usable=full['passed'],location=location,optimizer_runs=2,
                global_minimum_claimed=False,local_minimum_claimed=False)
