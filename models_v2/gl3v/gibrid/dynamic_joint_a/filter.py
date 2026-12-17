"""Pure receipt filter: each key once, correlated partial same-day observations."""
from dataclasses import dataclass
import math
import numpy as np
from .parameters import readonly
from .maths import multiply,vector,symmetric,solve_cholesky,propagated


@dataclass(frozen=True)
class State:
    day: int
    mean: np.ndarray
    covariance: np.ndarray
    nll: float
    marks: tuple
    seen: frozenset


def begin(parameters,day,mean=None,covariance=None,nll=0.,marks=(),seen=frozenset()):
    if not isinstance(day,int):raise ValueError('A_INTEGER_CIVIL_DAY')
    m=len(parameters.alpha);p=m+1
    x=np.zeros(p) if mean is None else np.asarray(mean,float)
    P=np.diag(parameters.stationary) if covariance is None else np.asarray(covariance,float)
    if x.shape!=(p,) or P.shape!=(p,p):raise ValueError('A_STATE_SHAPE')
    augmented=np.zeros((p+m,p+m));augmented[:p,:p]=P;augmented[p:,p:]=parameters.measurement
    return State(day,readonly(np.r_[x,np.zeros(m)]),readonly(augmented),float(nll),tuple(marks),frozenset(seen))


def advance(parameters,state,day):
    if not isinstance(day,int) or day<state.day:raise ValueError('A_NONCAUSAL_RECEIPT')
    if day==state.day:return state
    p=len(parameters.phi)
    m,P=propagated(state.mean[:p],state.covariance[:p,:p],parameters,day-state.day)
    return begin(parameters,day,m,P,state.nll,state.marks,state.seen)


def receive(parameters,state,day,marks):
    """marks=(name_index,status,value); invalid statuses retain keys without log."""
    current=advance(parameters,state,day);n=len(parameters.alpha);p=n+1
    seen=set(current.seen);audit=list(current.marks);ids=[];values=[]
    for index,status,value in marks:
        if not isinstance(index,int) or not 0<=index<n:raise ValueError('A_NAME_INDEX')
        if status not in ('POSITIVE','ZERO','MISSING','INVALID'):raise ValueError('A_TYPED_MARK_STATUS')
        key=(day,index)
        if key in seen:raise ValueError('A_DUPLICATE_RV_RECEIPT')
        seen.add(key);audit.append((day,index,status))
        if status=='POSITIVE':
            if not math.isfinite(value) or value<=0:raise ValueError('A_POSITIVE_MARK_DOMAIN')
            ids.append(index);values.append(float(value))
    if not ids:return State(day,current.mean,current.covariance,current.nll,tuple(audit),frozenset(seen))
    G=np.column_stack((parameters.loading[ids],np.eye(n)[ids]))
    residual=np.log(values)-parameters.alpha[ids]+np.diag(parameters.measurement)[ids]*.5-vector(G,current.mean)
    PG=multiply(current.covariance,G.T);S=symmetric(multiply(G,PG));chol=np.linalg.cholesky(S)
    solved=solve_cholesky(chol,residual)
    gain=solve_cholesky(chol,PG.T).T
    mean=current.mean+vector(gain,residual)
    T=np.eye(len(mean))-multiply(gain,G)
    covariance=symmetric(multiply(multiply(T,current.covariance),T.T))
    increment=.5*(len(ids)*math.log(2*math.pi)+2*sum(math.log(float(v)) for v in np.diag(chol))
                  +math.fsum(float(a*b) for a,b in zip(residual,solved)))+sum(math.log(v) for v in values)
    if not math.isfinite(increment) or not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ArithmeticError('A_NONFINITE_INNOVATION')
    return State(day,readonly(mean),readonly(covariance),current.nll+increment,tuple(audit),frozenset(seen))


def posterior(parameters,state):
    p=len(parameters.phi)
    return state.mean[:p].copy(),state.covariance[:p,:p].copy()
