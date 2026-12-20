"""Calendar training and a separate restart count. No return-based fitting."""
from dataclasses import replace
import numpy as np
from k12dev import past
from rules90 import estimate
from performance import contrast
from .daily import lag
from .auction import PAIRS,GROUPS,opening
from .rules121 import distance
FILES=('auction.py','rules121.py','../rules90.py')


def ready(g,delta):
    n=np.zeros(g.shape[1],int)
    ok=np.zeros_like(g,bool)
    for i,d in enumerate(delta):
        if d>3:
            n.fill(0)
        ok[i]=n>=20
        n+=np.isfinite(g[i])
    return ok


def rules(p):
    u=opening(p)
    g=u.shock
    raw=np.log(p.close[:,:,51]/u.reference)
    x=lag(raw)
    y=p.calendar.year.to_numpy()
    training=(y>=2015)&(y<=2016)
    a,s=estimate(raw[training],250)
    _,b=estimate(g[training],250)
    adaptive=np.full_like(x,np.nan)
    for t in range(2017,2022):
        adaptive[y==t]=estimate(raw[y==t-1],120)[1]
    center=past(x,60,120)
    scale=past(x,60,120,mad=True)
    ok=(y>=2017)[:,None]&np.isfinite(x+g)&(adaptive>0)&(b>0)&(s>0)&(scale>0)&(u.scale>0)
    def event(m,w,k,go=True):
        return ok&(((x<0)&(x<m-2*w))|((g < -2*k)&(p.close[:,:,1]<u.anchor)&go))
    seq=[event(a,s,b),event(a,adaptive,b),event(a,s,b,ready(g,distance(p.calendar))),
         event(center,scale,u.scale)]
    return {k:replace(u,entry=2,signal=v,accept=v) for k,v in zip('ABCD',seq)}


def detail2(p,b,arr,cfg):
    info={}
    for k in 'ABCD':
        days=p.days[p.days.year>=2017]
        dates=((p.days.year>=2017)&(p.days.year<=2018),p.days.year>=2019)
        net=arr[k]['net']
        info[k]=dict(annual=net.sum()/cfg.capital*365.25/((days[-1]-days[0]).days+1),
                halves=[net[v].sum()/100 for v in dates],
                against=contrast(p,arr[k],arr['A'],cfg,0,False)['different'])
    return info
