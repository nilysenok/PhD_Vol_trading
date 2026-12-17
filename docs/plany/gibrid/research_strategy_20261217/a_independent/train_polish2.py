"""Direct BOTH-endpoint POLISH2; frozen existing refinement, no restart/refit."""
import copy
import numpy as np
from .train_refine import refine


def polish(old,location,batches,tau,options,emit=None):
    n=len(location);d=4*n+1+n*(n+1)//2
    if not old['passed'] or any(not old[k]['passed'] or old[k]['free_gradient_inf']>1e-9 for k in ('diagonal','full')):
        raise ValueError('POLISH2 requires both completed own1e-9 endpoints')
    if options['gtol']!=1e-10 or options['maxiter']!=2000 or tau!=1.:raise ValueError('fixed POLISH2 target/budget/tau')
    points={}
    for label,free in (('diagonal',np.r_[np.arange(n),np.arange(2*n+1,d)]),('full',np.arange(d))):
        point=copy.deepcopy(old[label]);point['theta']=np.asarray(point['theta'],float).copy()
        if point['iterations']>=options['maxiter'] and point['free_gradient_inf']>options['gtol']:
            points[label]=dict(point,status='POLISH2_NO_REMAINING_BUDGET',passed=False)
        else:points[label]=refine(point,free,location,batches,tau,options)
        if points[label]['passed'] and points[label]['free_gradient_inf']>options['gtol']:
            points[label]=dict(points[label],passed=False,status='POLISH2_ORIGINAL_GRADIENT_NOT_MET')
        if emit is not None:emit(label,points[label])
        if not points[label]['passed']:return dict(status='POLISH2_FAILED',passed=False,failed_family=label,**points)
    selected='FULL' if points['full']['J']<points['diagonal']['J'] else 'DIAGONAL'
    return dict(status='POLISH2_COMPLETE',passed=True,**points,selected=selected,
          selected_theta=points[selected.lower()]['theta'],location=location,polish_calls=2,
          old_statuses_preserved=True,prior_or_spectral_restart=False,inverse_hessian_cache='UNAVAILABLE_FROZEN_REFINE_DOES_NOT_RETURN_IT',
          global_minimum_claimed=False,local_minimum_claimed=False)
