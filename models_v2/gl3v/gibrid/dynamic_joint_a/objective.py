"""Fixed-parameter synthetic-compatible likelihood evaluation, never a solver."""
import math
from .parameters import decode
from .filter import begin,receive


def evaluate(theta,location,batches,tau):
    if not math.isfinite(tau) or tau<=0:raise ValueError('A_SYMBOLIC_TAU_POSITIVE_REQUIRED')
    par=decode(theta,location);batches=tuple(batches)
    if not batches:raise ValueError('A_EMPTY_QUALIFIED_DOMAIN')
    state=begin(par,batches[0][0])
    for day,marks in batches:state=receive(par,state,day,marks)
    penalty=math.fsum(float(v)**2 for v in theta)/(2*tau*tau)
    return dict(nll=state.nll,penalty=penalty,J=state.nll+penalty,state=state,parameters=par,
                parameter_integration=False,optimizer_run=False)
