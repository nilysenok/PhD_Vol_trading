"""Numerical amendment: one precision-triggered refinement; unchanged objective."""
import math
import numpy as np
from .gradient_data import Prepared
from .parameters import dimension,readonly
from .optimizer_start import location,full_start
from .centered_step import once
from .optimizer_step import validate


def solve(prepared,domain_start,cut,tau,options,resume_diagonal=None):
    validate(options)
    if not isinstance(prepared,Prepared):raise ValueError('A_PREPARED_PAST_REQUIRED')
    if isinstance(domain_start,bool) or isinstance(cut,bool) or not isinstance(domain_start,int) or not isinstance(cut,int) or domain_start>=cut:
        raise ValueError('A_DECLARED_QUALIFIED_CIVIL_DOMAIN_REQUIRED')
    if any(not domain_start<=batch.day<cut for batch in prepared.batches):
        raise ValueError('A_FUTURE_OR_OUTSIDE_DOMAIN_BATCH')
    if isinstance(tau,bool) or not math.isfinite(tau) or tau<=0:raise ValueError('A_SYMBOLIC_TAU_POSITIVE_REQUIRED')
    try:reference=location(prepared)
    except ValueError as error:
        return dict(status='UNAVAILABLE_LOCATION',passed=False,reason=str(error),optimizer_runs=0)
    m=prepared.names;d=dimension(m);mode=np.zeros(d)
    free=np.r_[np.arange(m),np.arange(2*m+1,d)]
    diagonal=once(mode,free,reference,prepared,tau,options,resume=resume_diagonal)
    if not diagonal['passed']:
        return dict(status='DIAGONAL_FAILED',passed=False,diagonal=diagonal,full=None,
            optimizer_runs=1,selected=None,location=reference)
    start,spectral=full_start(diagonal['theta'],prepared,reference,domain_start,cut)
    full=once(start,np.arange(d),reference,prepared,tau,options)
    selected='FULL' if full['J'] is not None and full['J']<diagonal['J'] else 'DIAGONAL'
    point=full if selected=='FULL' else diagonal
    return dict(status='COMPLETED' if full['passed'] else 'FULL_FAILED',passed=bool(full['passed']),
        optimizer_runs=2,selected=selected,selected_theta=readonly(point['theta']),selected_J=point['J'],
        diagonal=diagonal,full=full,location=reference,spectral=spectral,
        selected_point_usable=bool(full['passed']),selection_uses_past_J_only=True,
        exact_tie_selects_diagonal=True,global_minimum_claimed=False,local_minimum_claimed=False,
        source_reads=0,historical_fit=False)
