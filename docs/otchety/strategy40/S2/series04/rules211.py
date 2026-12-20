"""Forward schedule with admission determined on original signal dates."""
import numpy as np
from dataclasses import replace
from .rules181 import GROUPS,PAIRS,lag
from .rules184 import source,FILES as PRIOR
from .longbook import order

FILES=(*PRIOR,'rules184.py')


def schedule(dates,month,key):
    used=set()
    out=[]
    for a,d in enumerate(dates):
        if key=='A':
            t=d+5
        elif key=='B':
            if a<5:
                continue
            t=d+int(np.ceil(np.median(np.diff(dates[a-5:a]))))
        else:
            t=month.searchsorted(month[d],side='right')
        if t+4<len(month) and not any(v in used for v in range(t,t+5)):
            out.append((d,t))
            used.update(range(t,t+5))
    return out


def rules(p):
    z,s,u=source(p)
    e=lag(u)==1
    month=p.calendar.values.astype('datetime64[M]')
    orders={}
    p.moves={}
    for k,h in GROUPS:
        left,right=np.zeros_like(e),np.zeros_like(e)
        p.moves[k]={}
        for j in range(e.shape[1]):
            dates=np.flatnonzero(e[:,j])
            for i,t in schedule(dates,month,k):
                p.moves[k][i,j]=t,j
                left[i,j]=right[t,j]=True
        for key,a in ((k,left),(h,right)):
            orders[key]=replace(order(p,lag(z),lag(s),a,224,2),reference=lag(p.close[:,:,45]))
    p.real=e
    return orders


def common(p,x,y):
    mask=(x['q']>0)&(y['q']>0)
    def value(r):
        r=r[mask]
        i=r['day']+p.first
        return r['net']/r['debit']-(p.market[i+r['sell']//54,r['sell']%54,0]/p.market[i,r['buy'],0]-1)
    delta=np.minimum(x['debit'][mask],y['debit'][mask])*(value(x)-value(y))/100
    a=x['day'][mask]<p.split
    masks=[h&np.isfinite(delta) for h in (a,~a)]
    return dict(paired=[v.sum() for v in masks],equal=[delta[v].sum() for v in masks],
                other=(x['net']-y['net'])[~mask].sum()/100)


def detail(p,b,arr,cfg):
    extra={}
    for k,h in GROUPS:
        x=b[k]
        lookup={(r['day']+p.first,r['j']):r for r in b[h]}
        y=np.array([lookup[p.moves[k][r['day']+p.first,r['j']]] for r in x],dtype=x.dtype)
        net=arr[k]['net']-arr[h]['net']
        net[np.isin(p.days.values,np.array(['2020-03-19','2020-03-20','2020-03-24'],'datetime64[D]'))]=0
        extra[k]=dict(**common(p,x,y),lag=np.median(y['day']-x['day']),
                      coincidence=(p.real[y['day']+p.first,y['j']]&(y['q']>0)).sum(),
                      march=[v.sum()/100 for v in np.split(net,[p.split])])
    return extra


def checks(k,s):
    return dict(march=min(s['base']['extra'][k]['march'])>0)
