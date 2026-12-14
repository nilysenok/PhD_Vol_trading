"""K546. Dimensionless shocks, information per realization day and per episode."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import edge541 as edge, krug531_533 as spell
from .krug531_533 import warmup, execute, KEY, K, ROOT, day

FEATURES = ['B',*edge.COMMON,'edge','episode']


def preflight():
    paths = ['pool513','day528','flow530','duration531','edge541','precision541','scale543','shrink544','mix545']
    subprocess.run([sys.executable,'-m','pytest','-q',
        *[f'tests/gl3v_gibrid/test_{p}.py' for p in paths]],check=True)


def episodes(x,v):
    # Source day, never the day on which a response will be learned.
    source = x.date.where(v.F&v.X.notna()&v.X.ne(0))
    return source.groupby(x.ticker).ffill(limit=21).groupby(x.ticker).shift()


@lru_cache(None)
def prepare(end):
    x,z,v = edge.prepare(end)
    x = x.assign(episode=episodes(x,v))
    if (x.episode>=x.date).any():
        raise ValueError('future episode')
    z = z.merge(x[KEY+['episode']],on=KEY,validate='many_to_one')
    return x,z,v


def root(z,r,w,count):
    if count<22 or not np.any(z):
        return 0.
    def score(a):
        return (w*z*(1-r*np.exp(-a*z))).sum()+22*a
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


def residual(w,s,projection):
    center,mean,b = projection
    return s-mean-np.einsum('ni,i->n',w-center,b)


def normalize(w,s,projection,sigma):
    if not sigma:
        return np.zeros(len(s))
    return np.tanh(residual(w,s,projection)/sigma)


def project(w,s):
    if not len(s):
        return (np.zeros(w.shape[1]),0.,np.zeros(w.shape[1])),0.
    mean = w.mean(0)
    z = w-mean
    beta = np.linalg.solve(np.einsum("ni,nj->ij",z,z)+22*np.eye(w.shape[1]),np.einsum("ni,n->i",z,s-s.mean()))
    p = mean,s.mean(),beta
    sigma = 0. if np.ptp(s)==0 else np.sqrt(np.mean(residual(w,s,p)**2))
    return p,sigma


def personal(w,s,r,episode):
    projection,sigma = project(w,s)
    v = normalize(w,s,projection,sigma if len(s)>=22 else 0.)
    weights = episode.groupby(episode).transform('size').rdiv(1.).fillna(0.).to_numpy()
    count = episode.nunique()
    return (projection,sigma,len(s),count,root(v,r,np.ones(len(v)),len(v)),
            root(v,r,weights,count)),v


def pooled(data):
    all_rows = pd.concat(data,ignore_index=True)
    by = all_rows.groupby('tp')
    n = by.r.transform('size')
    avg = by.r.transform('mean')
    ok = n.ge(2)&avg.gt(0)
    days = all_rows.tp[ok].nunique()
    return days,root(all_rows.v[ok].to_numpy(),(all_rows.r[ok]/avg[ok]).to_numpy(),
                     (1/n[ok]).to_numpy(),days)


def fit(data,cut):
    model = day.fit(data,cut)
    z = data[1]
    result = {}
    common = {}
    train = z[(z.tp<cut)&~z.drop_train]
    for h in day.HS:
        blocks = []
        for t,g in train[train.h.eq(h)].groupby('ticker'):
            p = spell.base_fit(g,model[h].loc[t,22])
            r = g.y.to_numpy()/spell.baseline(g,h,*p)[1]
            w = g[edge.COMMON].to_numpy()
            width = spell.estimate(w[:,:2],w[:,2],r)
            d = np.exp(spell.predict(w[:,:2],w[:,2],width)[0])
            r = g.y.to_numpy()/(spell.baseline(g,h,*p)[1]*d)
            s = g.edge.to_numpy()
            ok = np.isfinite(w).all(1)&np.isfinite(s)
            pars,v = personal(w[ok],s[ok],r[ok],g.episode[ok])
            result[h,t] = p,width,pars
            blocks.append(pd.DataFrame(dict(tp=g.tp[ok],r=r[ok],v=v)))
        common[h] = pooled(blocks) if blocks else (0,0.)
    return model,result,common


def adjust(q,h,model):
    stat,params,common = model
    days,pooled_gamma = common[h]
    v = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    details = []
    for t,g in q.groupby('ticker'):
        w = g[edge.COMMON].to_numpy()
        s = g.edge.to_numpy()
        if (h,t) in params:
            p,width,par = params[h,t]
        else:
            p = (stat[h].loc[t,22],)
            width = spell.estimate(w[:0,:2],w[:0,0],w[:0,0])
            par = personal(w[:0],s[:0],s[:0],g.episode.iloc[:0])[0]
        c = spell.baseline(g,h,*p)[1]
        d = c*np.exp(spell.predict(w[:,:2],w[:,2],width)[0])
        v.loc[g.index,0] = c
        v.loc[g.index,'v0'] = c
        projection,sigma,n,count,own,separate = par
        a = normalize(w,s,projection,sigma if n>=22 else 0.)
        for k,gamma in zip(K,[own,pooled_gamma,separate]):
            ok = np.isfinite(w).all(1)&np.isfinite(s)
            if k==63:
                ok &= g.episode.notna().to_numpy()
            shift = np.where(ok,gamma*a,0.)
            v.loc[g.index,k] = d*np.exp(shift)
            v.loc[g.index,f'd{k}'] = d
            details.append(dict(h=h,ticker=t,k=k,n=n,days=days,episodes=count,scale=sigma,
                gamma=gamma,available=int(ok.sum()),changed=int((abs(shift)>1.e-12).sum())))
    return v,details


if __name__=='__main__':
    check = '--check' in sys.argv
    preflight()
    day.early(543,sys.modules[__name__],check)
    df = pd.read_csv(ROOT/'early_543/validation.csv')
    ref = pd.read_csv(ROOT/'early_541/validation.csv')
    cols = ['branch','block','h','k','n','control','diagonal']
    pd.testing.assert_frame_equal(df[cols],ref[cols],check_exact=True)
