"""Supplied immutable H152-relative snapshots only; no source or OOF claims."""
from dataclasses import dataclass
import math
import numpy as np
from .ledger import TASKS

SOURCE_ADAPTER=False
TASK_ORDER=tuple(sorted(TASKS))


def issued_basis(context,rms,past_count):
    """Use the GIVEN own-past RMS snapshot; never estimate from outer data."""
    x=np.asarray(context,float);s=np.asarray(rms,float)
    if x.ndim!=1 or x.shape!=s.shape or type(past_count) is not int or past_count<0:
        raise ValueError('LEARNER_BASIS_SCHEMA')
    if past_count==0 or not np.isfinite(x).all() or not np.isfinite(s).all():return None
    if (s<0).any():raise ValueError('LEARNER_RMS_NEGATIVE')
    z=np.divide(x,s,out=np.zeros_like(x),where=s>0)
    if not np.isfinite(z).all():raise ArithmeticError('LEARNER_BASIS_UNREPRESENTABLE')
    return tuple(np.r_[1.,np.maximum(z,0)/(1+abs(z)),np.maximum(-z,0)/(1+abs(z))])


@dataclass(frozen=True)
class Row:
    key: str
    task: tuple
    origin: int
    target: int
    known: tuple
    phi: object
    ratio: float
    cohort: str

    def __post_init__(self):
        if self.task not in TASKS or type(self.origin) is not int or type(self.target) is not int or self.target<=self.origin:
            raise ValueError('LEARNER_NATIVE_CLOCK')
        if len(self.known)!=2 or type(self.known[0]) is not int or self.known[1] not in (0,1) or tuple(self.known)<(self.target,1):
            raise ValueError('LEARNER_RECEIPT_CLOCK')
        if not isinstance(self.key,str) or not self.key or not isinstance(self.cohort,str) or not self.cohort:
            raise ValueError('LEARNER_IDENTITY')
        if not math.isfinite(self.ratio) or self.ratio<=0:raise ValueError('LEARNER_POSITIVE_RATIO')
        object.__setattr__(self,'ratio',float(self.ratio));object.__setattr__(self,'known',tuple(self.known))
        if self.phi is not None:
            p=tuple(float(v) for v in self.phi)
            if not p or len(p)%2!=1 or p[0]!=1 or not all(math.isfinite(v) and 0<=v<=1 for v in p):
                raise ValueError('LEARNER_ISSUED_BASIS')
            k=(len(p)-1)//2
            if any(p[i+1]*p[i+1+k]!=0 for i in range(k)):raise ValueError('LEARNER_SIGN_ARMS')
            object.__setattr__(self,'phi',p)


@dataclass(frozen=True)
class Prepared:
    task: tuple
    cut: int
    cohort: str
    width: int
    teachers: tuple
    events: tuple
    records: tuple
    inner_bank_queries: int


def prepare(rows,task,cut,cohort,width):
    if task not in TASKS or type(cut) is not int or type(width) is not int or width<1 or width%2!=1:
        raise ValueError('LEARNER_PREPARED_SCOPE')
    rows=tuple(rows)
    if len({r.key for r in rows})!=len(rows) or len({(r.task,r.origin,r.cohort) for r in rows})!=len(rows):
        raise ValueError('LEARNER_DUPLICATE_ISSUE')
    selected=tuple(r for r in rows if r.cohort==cohort and r.target<cut and r.known[0]<cut)
    if any(r.phi is not None and len(r.phi)!=width for r in selected):raise ValueError('LEARNER_BASIS_VERSION')
    teachers=tuple(sorted((r for r in selected if r.task==task),key=lambda r:r.origin))
    events=tuple(sorted((max(r.known,(r.target+1,0)),r.key,r) for r in selected if r.phi is not None))
    informative=sum(r.phi is not None and bool(events) and events[0][0]<=(r.origin,1) for r in teachers)
    return Prepared(task,cut,cohort,width,teachers,events,selected,informative)
