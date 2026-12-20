"""Forward use of disjoint calendar years and trailing complete observations."""
from dataclasses import replace
import numpy as np
from .rules165 import rules as start,FILES as HISTORY,PAIRS,GROUPS
from .night import filtered,normal
FILES=(*HISTORY,'rules165.py')


def counts(mask):
    total=np.vstack([np.zeros((1,mask.shape[1])),mask.cumsum(0)])
    i=np.arange(len(mask))
    return total[(i-1).clip(min=0)]-total[(i-252).clip(min=0)]


def rules(p):
    u=start(p)['B']
    years=p.calendar.year.to_numpy()
    a,b,c=[np.zeros_like(u.signal) for _ in range(3)]
    y=np.full_like(u.reference,np.nan)
    w=y.copy()
    i,j=np.where(u.signal&(years[:,None]>=2016))
    t=u.anchor[i,j].astype(int)
    entry=p.open[i,j,46]
    sale=p.open[i+1,j,t]
    prior=p.close[i+1,j,t-1]
    ok=np.isfinite(entry+sale+prior)&(years[i]==years[i+1])
    y[i[ok],j[ok]]=(sale/entry-1-.0014)[ok]
    w[i[ok],j[ok]]=(abs(entry/u.reference[i,j]-1)+abs(sale/prior-1)+.0014)[ok]
    for year in np.unique(years[years>=2017]):
        cost=w[years==year-1]
        m=np.array([np.nanmedian(v) if np.isfinite(v).sum()>=3 else np.nan for v in cost.T])
        if np.isfinite(m).any():
            b[years==year]=m<=np.nanmedian(m)
    fixed=y[years==2016]
    a[:]=(np.isfinite(fixed).sum(0)>=3)&(np.nansum(fixed,axis=0)>0)
    c[:]=counts(np.isfinite(y))>=5
    e=u.signal&(years[:,None]>=2017)
    return {k:replace(u,signal=e,accept=e&v) for k,v in zip('ABCD',[a,b,c,e])}


def detail2(p,b,arr,cfg):
    extra=filtered(p,b,arr,cfg)
    days=p.days[p.days.year>=2017]
    duration=((days[-1]-days[0]).days+1)/365.25
    for k in 'ABC':
        extra[k]['annual']=b[k]['net'].sum()/cfg.capital/duration
    return extra


def checks(k,s):
    a=s['base']['arms'][k]
    return dict(**normal(k,s),year=a['net']>max(a['years'].values()))
