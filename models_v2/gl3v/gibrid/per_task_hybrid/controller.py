"""Pure51-task controller: frozen maps, supplied quotes, no source/closed reads."""
import math
from dataclasses import replace
from types import MappingProxyType
from .ledger import Ledger,TASKS
from .risk import estimate


def action(logratio,lower,upper,barrier):
    """Unique convex ray solution; no forecast training or family search."""
    b=logratio
    if not b:return 0.,0.
    r=lower if b>0 else upper;logr=math.log(r)
    if b*(1-r)>=0:return 0.,0.
    lo,hi=0.,1.
    for _ in range(60):
        w=(lo+hi)/2
        if w in (lo,hi):break
        exponent=logr-w*b
        try:product=math.exp(exponent)
        except OverflowError:product=math.inf
        derivative=b*(1-product)+barrier*w/(1-w)
        if derivative<0:lo=w
        else:hi=w
    w=(lo+hi)/2
    if w==1:w=lo
    change=r*math.expm1(-w*b) if abs(w*b)<1 else math.exp(logr-w*b)-r
    value=change+w*b+barrier*(-math.log1p(-w)-w)
    if not math.isfinite(value):raise ArithmeticError('ACTION_UNREPRESENTABLE')
    return w,value


class Controller:
    source_adapter=False

    def __init__(self,policies,context_size):
        if set(policies)!=TASKS:raise ValueError('EXACT51_TASK_POLICIES')
        if type(context_size) is not int or context_size<0:raise ValueError('CONTEXT_SIZE')
        if any(any(i>=context_size for i in p.features) for p in policies.values()):raise ValueError('FEATURE_OUTSIDE_SCHEMA')
        self._policies=dict(policies);self.ledger=Ledger(context_size)

    @property
    def policies(self):return MappingProxyType(self._policies)

    def decide(self,key,task,origin,branch,quotes,context,context_version,mark_version,phase='LATE'):
        if phase!='LATE':raise ValueError('NO_H152_09_CONTROLLER')
        if task not in self.policies:raise ValueError('TASK')
        if len({q.profile for q in quotes})!=len(quotes):raise ValueError('DUPLICATE_PROFILE')
        eligible={q.profile:replace(q,value=float(q.value)) for q in quotes if q.eligible(task,origin,branch)}
        anchor=eligible.get('H152')
        self.ledger.issue(key,task,origin,branch,context,context_version,mark_version,anchor)
        if anchor is None:return dict(status='UNAVAILABLE_H152',forecast=None,selected=None,weight=0.)
        current=self.ledger.issues[key];policy=self.policies[task]
        fitted=estimate(self.ledger.mature(current),current,policy)
        base=dict(status=fitted['status'],forecast=anchor.value,selected='H152',weight=0.,risk=fitted)
        if fitted['status']!='READY':return base
        if fitted['lower']<=1<=fitted['upper']:return dict(base,status='UNCERTAIN_ANCHOR')
        candidates=[];loganchor=math.log(anchor.value)
        for profile in policy.experts:
            if profile in eligible and profile!='H152':candidates.append((profile,math.log(eligible[profile].value)-loganchor))
        if policy.allow_error:candidates.append(('OWN_ERROR',math.log(fitted['mean'])))
        best=(0.,'H152',0.,0.)
        for profile,b in sorted(candidates):
            w,value=action(b,fitted['lower'],fitted['upper'],fitted['barrier'])
            if value<best[0]:best=value,profile,w,b
        value,profile,w,b=best
        forecast=math.exp(loganchor+w*b)
        if not math.isfinite(forecast) or forecast<=0:raise ArithmeticError('HYBRID_UNREPRESENTABLE')
        return dict(base,status='SELECTED' if profile!='H152' else 'ANCHOR',forecast=forecast,
            selected=profile,weight=w,past_risk_objective=value,anchor_weight=1-w,
            family=profile,new_source_reads=0)

    def observe(self,*args,**kwargs):self.ledger.observe(*args,**kwargs)
