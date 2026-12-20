"""Calendar decision and subsequent actual weekend charges are distinct."""
from datetime import timedelta
import numpy as np
from . import horizon
from .horizon import (VARIABLE,GROUPS,trade,conditional,condition_power as power,CONDITIONAL as PAIRS,
                      FILES,condition_checks as checks)


def fits(day):
    remaining=4
    projected=day
    while remaining:
        projected+=timedelta(days=1)
        if projected.weekday()<5:
            remaining-=1
    return projected.month==day.month


@conditional
def choose(p,k,i,j,o,q,cost,cfg):
    d=i-p.first
    if k=='A':
        return next((h*54+8 for h in range(4,8) if p.days[d+h].weekday()==4),440)
    if k=='B':
        for h in range(5,8):
            previous,current=p.days[d+h-1:d+h+1]
            if current.weekday()==0 and previous.weekday()==4 and (current-previous).days==3:
                return h*54+8
        return 440
    return 440 if fits(p.days[d+4]) else 224


def rules(p):
    return horizon.run(p,choose)


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    lengths=np.r_[0,np.diff(p.days.values.astype('datetime64[D]').astype(int))]
    for k in 'ABCTUX':
        spans=np.zeros((2,5))
        next_gap={}
        wrong=0
        for a in b[k]:
            if not a['q']:
                continue
            d=int(a['day'])
            end=d+int(a['sell'])//54
            periods=lengths[d+1:end+1]
            w=periods>=3
            bill=p.rf[d+1:end+1]*a['debit']/100
            spans[int(d>=p.split)]+=[periods.sum(),w.sum(),periods[w].sum(),bill.sum(),bill[w].sum()]
            if k=='A' and a['nday']==-1 and end<d+8:
                h=str(lengths[end+1])
                next_gap[h]=next_gap.get(h,0)+1
            if k=='C' and a['nday']==-1:
                wrong+=int((end==d+8)!=(p.days[d+4].month==p.days[d+8].month))
        z[k].update(calendar=spans,following=next_gap,miss=wrong)
    return z
