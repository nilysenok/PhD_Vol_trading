"""K530. Sharing conditional slope information across tasks with delayed feedback."""
import sys
import numpy as np
import pandas as pd
from functools import lru_cache
from . import krug525_527 as initial, krug522_524 as common
from .krug525_527 import (K,KEY,HS,ENDS,ROOT,boundary,source,forecast,memory,root,residual)


def solve(z,r,m):
    if m==0:
        return root(z,r)
    def score(g):
        return (z*(1-r*np.exp(-g*z))).sum()+22*(g-m)
    if score(-1.)>=0:
        return -1.
    if score(1.)<=0:
        return 1.
    lo,hi = -1.,1.
    for _ in range(54):
        g = (lo+hi)*.5
        if score(g)>0:
            hi = g
        else:
            lo = g
    return (lo+hi)*.5


def reliability(z,r,quarter,b):
    if abs(b)>=1.:
        return 0.
    _,idx = np.unique(quarter,return_inverse=True)
    t = r*np.exp(-b*z)
    s = np.bincount(idx,weights=z*(1-t))
    if len(s)<3:
        return 0.
    a = np.bincount(idx,weights=t*z*z)
    info = a.sum()
    delta = s/(22+info-a)
    v = (len(s)-1)*np.var(delta)
    return (info/(info+22))*b*b/(b*b+v) if b*b+v>1.e-12 else 0.


def weighted(b,w):
    active = b[w>0]
    if np.ptp(active)==0:
        return active[0]
    return np.average(b,weights=w)


def centers(i,h,bank):
    # The bank is fixed before transfers. No recipient is its own donor at h.
    others = [j for j,t in bank if t==h and i!=j]
    off = [k for k in HS if k!=h]
    own = all((i,k) in bank for k in off)
    personal = np.mean([bank[i,k][0] for k in off]) if own else 0.
    if not others:
        return {0:0.,5:0.,22:personal,63:0.}
    b,w = np.array([bank[j,h] for j in others]).T
    avg = b.mean()
    neighbor = avg
    if own and all((j,k) in bank for j in others for k in off):
        dist = np.array([sum((bank[i,k][0]-bank[j,k][0])**2 for k in off) for j in others])
        neighbor = weighted(b,1/(1+22*dist))
    return {0:avg,5:neighbor,22:personal,63:weighted(b,w) if w.sum()>1.e-12 else 0.}


def fit(data,cut):
    x,g,raw = data
    pars = memory.parameters(raw,cut,np.sort(x.ticker.unique()))
    train = g.loc[g.tp.lt(cut)&~g.drop_train]
    tasks,bank = {},{}
    for h in HS:
        rows = train.loc[train.h.eq(h)]
        r = rows.y/memory.adjust(rows,h,pars)[22]
        for name,p in rows.groupby('ticker'):
            y = r.loc[p.index].to_numpy()
            a,s,z = residual(p.offset.to_numpy(),p.runs.to_numpy(),y)
            b = root(z,y)
            tasks[name,h] = (a,s,z,y,b)
            if len(y)>=22 and y.sum()>0 and (y*z*z).sum()>1.e-12:
                bank[name,h] = (b,reliability(z,y,p.quarter.to_numpy(),b))
    models = {}
    for key,(a,s,z,r,b) in tasks.items():
        priors = centers(*key,bank) if key in bank else dict.fromkeys((0,*K),0.)
        slopes = {k:solve(z,r,m) if m else b for k,m in priors.items()}
        models[key] = (a,s,len(r),b,priors,slopes)
    return pars,models


def adjust(q,h,model):
    pars,models = model
    v = memory.adjust(q,h,pars)[22]
    out = pd.DataFrame({'v0':v,0:v,**{k:v for k in K},**{f'd{k}':v for k in K}})
    details = []
    for t,b in q.groupby('ticker'):
        fallback = dict.fromkeys((0,*K),0.)
        a,s,n,g0,m,g = models.get((t,h),(0.,0.,0,0.,fallback,fallback))
        z = b.runs.to_numpy()-a-s*b.offset.to_numpy()
        initial_v = v.loc[b.index]*np.exp(g0*z)
        equal_v = v.loc[b.index]*np.exp(g[0]*z)
        out.loc[b.index,0] = initial_v
        for k in K:
            out.loc[b.index,k] = v.loc[b.index]*np.exp(g[k]*z)
            out.loc[b.index,f'd{k}'] = equal_v
            diff = np.log(out.loc[b.index,k]/initial_v)
            details.append(dict(h=h,ticker=t,k=k,n=n,gamma=g[k],prior=m[k],
                                initial=g0,equal=g[0],changed=int((abs(diff)>1.e-12).sum())))
    valid = out.loc[q.B.notna()]
    if not (valid.gt(0)&np.isfinite(valid)).all(axis=None):
        raise ValueError('invalid transfer')
    return out,details


def prepare(end):
    return initial.prepare(end)


def validation(branch):
    return common.validation(branch,sys.modules[__name__])


@lru_cache(maxsize=44)
def train(period,b):
    return fit(prepare(ENDS[period]),boundary(period,b))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = prepare(ENDS[period])[0]
    q = p[KEY].merge(x[KEY+['B','offset','runs']],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0][list(K)]
    return forecast(p,v,n)


if __name__=='__main__':
    initial.preflight()
    common.early(527,validation)
