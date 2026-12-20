"""Only closed controls and past prices enter yearly updates."""
import numpy as np
from .rules213 import GROUPS,PAIRS,SECTOR,MATCH,rules as yearly,completed,detail as previous,FILES as PRIOR

FILES=(*PRIOR,'rules213.py')


def choose(p,k,d,j,history):
    year=p.years[d]
    if k=='D' or year==2015:
        return True
    if k=='A':
        return p.allowed[year][j]
    if k=='C':
        b=completed(history,p.years,year-1)
        group=b[SECTOR[b['j']]==SECTOR[j]]
        bad=(group['over_in']|group['over_out']).sum()
        return not len(group) or 3*bad<len(group)
    h=history[p.years[history['day']+history['sell']//54]<year]
    large=p.large[h['day'],h['j']]
    success=h['x']>=p.before[h['day'],h['j']]
    if large.all() or not large.any():
        return True
    delta=success[large].mean()-success[~large].mean()
    return delta==0 or p.large[d,j]==(delta>0)


def rules(p):
    r=yearly(p)
    p.adjust=choose
    p.before=p.close[p.first-1:-1,:,45]
    today=p.close[p.first:,:,45]
    p.large=today<=.97*p.before
    valid=np.isfinite(today+p.before)
    p.allowed={}
    for y in range(2016,2022):
        data=p.years<y
        n=valid[data].sum(0)
        freq=np.where(n,p.large[data].sum(0)/n.clip(min=1),np.nan)
        p.allowed[y]=freq<=np.nanmedian(freq)
    return r


def detail(p,b,arr,cfg):
    extra=previous(p,b,arr,cfg)
    best=max(range(2015,2022),key=lambda y:arr['D']['net'][p.years==y].sum())
    for k in 'ABC':
        delta=arr[k]['net']-arr['D']['net']
        extra[k].update(best=best,apart=delta[p.years!=best].sum()/100)
        del extra[k]['after']
    return extra


def checks(k,s):
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0,
                apart=all(s[h]['extra'][k]['apart']>0 for h in ('base','joint')))
