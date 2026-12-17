"""NUMERICAL_POLISH1: direct post-convergence refinement of BOTH old endpoints."""
import copy
import numpy as np
from .train_refine import refine


def polish(old,location,batches,tau,options,emit=None):
    n=len(location);d=4*n+1+n*(n+1)//2
    if not old['passed'] or any(not old[k]['passed'] or old[k]['free_gradient_inf']>1e-7 for k in ('diagonal','full')):
        raise ValueError('POLISH1 requires both completed old1e-7 endpoints')
    if options['gtol']!=1e-9 or options['maxiter']!=2000:raise ValueError('fixed POLISH1 target/budget')
    points={}
    for label,free in (('diagonal',np.r_[np.arange(n),np.arange(2*n+1,d)]),('full',np.arange(d))):
        point=copy.deepcopy(old[label])  # Honest CONVERGED, never a fabricated scipy2.
        point['theta']=np.asarray(point['theta'],dtype=float).copy()
        points[label]=refine(point,free,location,batches,tau,options)
        if emit is not None:emit(label,points[label])
        if not points[label]['passed']:
            return dict(status='POLISH1_FAILED',passed=False,failed_family=label,**points)
    selected='FULL' if points['full']['J']<points['diagonal']['J'] else 'DIAGONAL'
    return dict(status='POLISH1_COMPLETE',passed=True,**points,selected=selected,
                selected_theta=points[selected.lower()]['theta'],selected_point_usable=True,
                location=location,polish_calls=2,old_full_initialization_preserved=True,
                old_statuses_preserved=True,global_minimum_claimed=False,local_minimum_claimed=False)
