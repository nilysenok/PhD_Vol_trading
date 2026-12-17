"""Exact V2 normalized moments, target-rebased to avoid stale-age underflow."""
import heapq
import math
import numpy as np
from .learner_data import TASK_ORDER


def group(receiving,donor):
    if receiving==donor:return 0
    if receiving[0]==donor[0]:return 1
    return 2 if receiving[1]==donor[1] else 3


class Slot:
    def __init__(self,width):
        self.count=0;self.reference=0;self.logmass=0.;self.dlogmass=0.
        self.value=np.zeros((2,width));self.derivative=np.zeros_like(self.value)

    def insert(self,row,decay):
        term=np.array([row.phi,np.asarray(row.phi)*row.ratio],float)
        if not self.count:
            self.reference=row.target;self.value=term;self.count=1;return
        reference=max(self.reference,row.target)
        oldlog=self.logmass-decay*(reference-self.reference)
        oldgrad=self.dlogmass-(reference-self.reference)
        newlog=-decay*(reference-row.target);newgrad=-(reference-row.target)
        gap=abs(oldlog-newlog)
        small=math.exp(-gap)
        if small==0:raise ArithmeticError('LEARNER_COMPONENT_WEIGHT_UNREPRESENTABLE')
        if oldlog>=newlog:q=small/(1+small);p=1-q
        else:p=small/(1+small);q=1-p
        dp=p*q*(oldgrad-newgrad)
        self.derivative=p*self.derivative+dp*(self.value-term)
        self.value=p*self.value+q*term
        self.logmass=float(np.logaddexp(oldlog,newlog));self.dlogmass=p*oldgrad+q*newgrad
        self.reference=reference;self.count+=1
        if not np.isfinite(self.value).all() or not np.isfinite(self.derivative).all():
            raise ArithmeticError('LEARNER_MOMENT_UNREPRESENTABLE')


class Replay:
    """Can retain finite slots between queries; append only new immutable receipts."""
    def __init__(self,problem,theta,*,ambient=False):
        self.task=problem.task;self.width=problem.width;self.cohort=problem.cohort
        t=np.asarray(theta,float).copy();m=self.width
        if t.shape!=(m+5,) or not np.isfinite(t).all() or (t<0).any():
            raise ValueError('LEARNER_PARAMETER_DOMAIN')
        if not ambient and abs(float(t[m+1:].sum())-1)>1e-10:
            raise ValueError('LEARNER_QUERY_SIMPLEX')
        self.alpha=t[:m];self.decay=float(t[m]);self.kappa=t[m+1:]
        self.slots={k:Slot(m) for k in TASK_ORDER};self.queue=list(problem.events);heapq.heapify(self.queue)
        self.seen={r.key for r in problem.records};self.requests={(r.task,r.origin,r.cohort) for r in problem.records};self.previous=None

    def append(self,row):
        if row.key in self.seen or (row.task,row.origin,row.cohort) in self.requests:
            raise ValueError('LEARNER_IMMUTABLE_RECEIPT')
        if row.cohort!=self.cohort or (row.phi is not None and len(row.phi)!=self.width):
            raise ValueError('LEARNER_APPEND_COHORT')
        activation=max(row.known,(row.target+1,0))
        if self.previous is not None and activation<=(self.previous,1):
            raise ValueError('LEARNER_LATE_RETROACTIVE_APPEND')
        self.seen.add(row.key);self.requests.add((row.task,row.origin,row.cohort))
        if row.phi is not None:heapq.heappush(self.queue,(activation,row.key,row))

    def at(self,origin,phi):
        if type(origin) is not int or (self.previous is not None and origin<=self.previous):
            raise ValueError('LEARNER_QUERY_CHRONOLOGY')
        self.previous=origin
        while self.queue and self.queue[0][0]<=(origin,1):
            _,_,row=heapq.heappop(self.queue);self.slots[row.task].insert(row,self.decay)
        if phi is None:return 1.,np.zeros(self.width+5)
        phi=np.asarray(phi,float)
        if phi.shape!=(self.width,) or not np.isfinite(phi).all() or phi[0]!=1 or (phi<0).any() or (phi>1).any():
            raise ValueError('LEARNER_QUERY_BASIS')
        k=(self.width-1)//2
        if (phi[1:k+1]*phi[k+1:]!=0).any():raise ValueError('LEARNER_QUERY_SIGN_ARMS')
        total=np.zeros((2,self.width));dtotal=total.copy();bygroup=np.zeros((4,2,self.width))
        for task,slot in self.slots.items():
            if not slot.count:continue
            g=group(self.task,task);bygroup[g]+=slot.value
            total+=self.kappa[g]*slot.value;dtotal+=self.kappa[g]*slot.derivative
        x=self.alpha*phi;den=1+math.fsum(x*total[0]);num=1+math.fsum(x*total[1]);mu=num/den
        gradient=np.r_[phi*(total[1]-mu*total[0])/den,
            math.fsum(x*(dtotal[1]-mu*dtotal[0]))/den,
            [math.fsum(x*(g[1]-mu*g[0]))/den for g in bygroup]]
        if not math.isfinite(mu) or mu<=0 or not np.isfinite(gradient).all():
            raise ArithmeticError('LEARNER_PREDICTION_UNREPRESENTABLE')
        return mu,gradient
