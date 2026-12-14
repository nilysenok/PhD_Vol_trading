"""K526. Conditional second moments of the two legs of the first return."""
import math
import sys
import numpy as np
import pandas as pd
from . import krug522_524 as core
from .krug522_524 import memory, K, KEY, HS, ROOT, save

Z = ['z5','z22','z63']


def signals(a):
    cross = a.g*a.a
    ok = cross.notna()
    hist = cross.groupby(a.ticker).transform(
        lambda p:p.rolling(22).apply(math.fsum,raw=True))
    z = pd.DataFrame(dict(z5=np.sign(cross)+1,z22=(a.g**2>a.a**2).astype(float).where(ok),
                          z63=np.sign(hist)+1))
    return z.groupby(a.ticker).shift()


def dataset(a):
    x,b,raw = core.dataset(a)
    w = a[KEY+['g','a']]
    x = x.merge(w,on=KEY,validate='one_to_one')
    x[Z] = signals(x)
    b = b.merge(w.rename(columns={'date':'tp'}),on=['ticker','tp'],validate='many_to_one')
    b = b.merge(x[KEY+Z],on=KEY,validate='many_to_one')
    if not np.allclose((b.g+b.a)**2,b.boundary,rtol=1.e-10,atol=1.e-14):
        raise ValueError('target first return')
    return x,b,raw


def second(i,state,g,a,v,n):
    code = i*6+state
    counts = np.bincount(code,minlength=n*6).reshape(n,6)
    def element(u,prior):
        sums = np.bincount(code,weights=u/v,minlength=n*6).reshape(n,6)
        center = (sums.sum(0)+22*prior)/(counts.sum(0)+22)
        return (sums+22*center)/(counts+22)
    d,e,f = element(g*g,.25),element(a*a,.25),element(g*a,0.)
    if not np.all((d>=0)&(e>=0)&(f*f<=d*e*(1+1.e-10)+1.e-14)):
        raise ValueError('invalid second moments')
    return d+e,2*f


def state(q,k):
    return 3*q.above_boundary.fillna(0).to_numpy(int)+q[f'z{k}'].fillna(0).to_numpy(int)


def fit(data,cut):
    model = core.fit(data,cut)
    pars,names,_ = model
    _,b,_ = data
    matrices = {}
    for h in HS:
        t = b.loc[b.h.eq(h)&b.tp.lt(cut)&~b.drop_train]
        v = memory.adjust(t,h,pars)[22]
        for k in K:
            r = t.loc[t[f'z{k}'].notna()]
            matrices[h,k] = second(names.get_indexer(r.ticker),state(r,k),r.g.to_numpy(),
                                   r.a.to_numpy(),v.loc[r.index].to_numpy(),len(names))
    return model,matrices


def adjust(q,h,model):
    core_model,matrices = model
    pars,names,tables = core_model
    v = memory.adjust(q,h,pars)[22]
    ix = names.get_indexer(q.ticker)
    if (ix<0).any() or q.loc[q.B.notna(),['above_boundary','above_intra']].isna().any(axis=None):
        raise ValueError('name or state unavailable')
    intra = tables[h,5,'intra'][ix,q.above_intra.fillna(0).to_numpy(int)]
    o = tables[h,5,'boundary'][ix,q.above_boundary.fillna(0).to_numpy(int)]
    out = pd.DataFrame({'v0':v,0:v*(intra+o)})
    details = []
    for k in K:
        available = q[f'z{k}'].notna().to_numpy()
        d,c = (m[ix,state(q,k)] for m in matrices[h,k])
        out[f'd{k}'] = (v*(intra+d)).where(available,out[0])
        out[k] = (v*(intra+d+c)).where(available,out[0])
        if 'y' in q:
            diff = np.log(out[k]/out[f'd{k}']).to_numpy()
            for t,ind in q.groupby('ticker').indices.items():
                hit = ind[available[ind]]
                details.append(dict(h=h,ticker=t,k=k,n=len(ind),available=len(hit),
                    up=int((diff[hit]>1.e-12).sum()),down=int((diff[hit]<-1.e-12).sum()),
                    cross=c[hit].mean() if len(hit) else 0.))
    z = out.loc[q.B.notna()]
    if not (z.gt(0)&np.isfinite(z)).all(axis=None):
        raise ValueError('invalid matrix forecast')
    return out,details


def validation(branch):
    return core.validation(branch,sys.modules[__name__])


if __name__=='__main__':
    core.preflight()
    core.early(523,validation)
