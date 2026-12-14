"""K528. Filtering competing persistent and one-session changes."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import memory517 as memory, parts522 as audit
from .peers518 import residual,root
from .krug513_515 import (raw,forecast,source,warmup,run,boundary,ROOT,save,KEY,HS,VAL,K,ENDS)

SIGNALS = ['step','runs','shared']


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_break525.py',
                    'tests/gl3v_gibrid/test_memory517.py','tests/gl3v_gibrid/test_peers518.py',
                    'tests/gl3v_gibrid/test_measurement526.py','tests/gl3v_gibrid/test_parts522.py',
                    'tests/gl3v_gibrid/test_transfer527.py'],check=True)


def posterior(values):
    log = np.log(values)
    ref = log[:,:11]
    mu = np.where(np.ptp(ref,axis=1)==0,ref[:,0],ref.mean(axis=1))
    scale = np.sqrt((1+np.sum((ref-mu[:,None])**2,axis=1))/12)
    u = (log[:,11:]-mu[:,None])/scale[:,None]
    suffix = u[:,::-1].cumsum(axis=1)[:,::-1]
    den = np.arange(12,1,-1)
    step = .5*(suffix**2/den-np.log(den))
    pulse = .5*(u*u/2-np.log(2.))
    # Null has mass 11 times the mass of one alternative with a given starting date.
    scores = np.column_stack((step,pulse,np.full(len(u),np.log(11.))))
    weights = np.exp(scores-scores.max(axis=1,keepdims=True))
    weights /= weights.sum(axis=1,keepdims=True)
    m = weights[:,:11]*suffix/den
    signs = u>0
    p = signs.mean(axis=1)
    changes = np.count_nonzero(signs[:,1:]!=signs[:,:-1],axis=1)
    runs = (2*p-1)*(22*p*(1-p)-changes)/10
    return weights,m,runs


def aligned(w,m):
    # Input shape is (days, names, candidate start).
    others = (w.sum(axis=1,keepdims=True)-w)/16
    return (m*(others-others.mean(axis=2,keepdims=True))).sum(axis=2)


def signals(x):
    obs = x.rv.where(~x.broken&x.rv.gt(0))
    indices = []
    for ix in x.groupby('ticker').indices.values():
        if len(ix)>=22:
            indices.append(np.lib.stride_tricks.sliding_window_view(ix,22))
    out = pd.DataFrame(np.nan,index=x.index,columns=SIGNALS)
    if not indices:
        return out
    idx = np.concatenate(indices)
    idx = idx[np.isfinite(obs.to_numpy()[idx]).all(1)]
    if not len(idx):
        return out
    w,m,runs = posterior(obs.to_numpy()[idx])
    out.loc[idx[:,-1],'step'] = m.sum(1)
    out.loc[idx[:,-1],'runs'] = runs
    # Match the entire 11-date path on observed sessions before shifting to t.
    dates = x.date.to_numpy()[idx[:,11:]]
    _,group,count = np.unique(dates,axis=0,return_inverse=True,return_counts=True)
    group = group.ravel()
    ix = np.flatnonzero(count[group]==17)
    same = ix[np.argsort(group[ix],kind='stable')].reshape(-1,17)
    if len(same):
        out.loc[idx[same.ravel(),-1],'shared'] = aligned(w[same,:11],m[same]).ravel()
    return out.groupby(x.ticker).shift()


def dataset(a):
    x,z = memory.dataset(a)
    x[SIGNALS] = signals(x)
    if not x.step.notna().equals(x.B.notna()):
        raise ValueError('personal calendar')
    return x,z[z.h>0].merge(x[KEY+SIGNALS],on=KEY,validate='many_to_one'),z


@lru_cache(None)
def prepare(end):
    a = raw(end)
    ref = pd.read_csv(audit.OUT/'sources.csv')
    if set(ref.loc[ref.end.eq(end),'rv_sha'])!={audit.digest(a[KEY+['rv']])}:
        raise ValueError('A522 RV snapshot')
    return dataset(a)


def fit(data,cut):
    x,z,all_labels = data
    pars = memory.parameters(all_labels,cut,np.sort(x.ticker.unique()))
    models = {}
    tr = z[(z.tp<cut)&~z.drop_train]
    for h in HS:
        g = tr.loc[tr.h==h]
        truth = g.y/memory.adjust(g,h,pars)[22]
        for t,b in g.groupby('ticker'):
            for k,name in zip(K,SIGNALS):
                m = b[name].to_numpy()
                ok = np.isfinite(m)
                r = truth.loc[b.index].to_numpy()[ok]
                a,s,z1 = residual(b.offset.to_numpy()[ok],m[ok],r)
                models[h,t,k] = (a,s,root(z1,r),len(r))
    return pars,models


def adjust(q,h,model):
    pars,models = model
    v0 = memory.adjust(q,h,pars)[22]
    out = pd.DataFrame({0:v0,**{k:v0 for k in K}})
    diagnostics = []
    for t,b in q.groupby('ticker'):
        for k,name in zip(K,SIGNALS):
            a,s,g,n = models.get((h,t,k),(0.,0.,0.,0))
            m = b[name].to_numpy()
            shift = np.where(np.isfinite(m),g*(m-a-s*b.offset.to_numpy()),0.)
            out.loc[b.index,k] = v0.loc[b.index]*np.exp(shift)
            diagnostics.append(dict(h=h,ticker=t,k=k,gamma=g,n=n,
                available=int(np.isfinite(m).sum()),changed=int((abs(shift)>1.e-12).sum())))
    z = out.loc[q.B.notna()]
    if not (np.isfinite(z)&z.gt(0)).all(axis=None):
        raise ValueError('invalid forecast')
    return out,diagnostics


def validation(branch):
    year = VAL[branch]
    data = prepare(f'{year}-12-31')
    _,a,_ = data
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    scores,details = [],[]
    for block in blocks:
        model = fit(data,block.start_time)
        q = a.loc[(a.date>=block.start_time)&(a.tp<=block.end_time)]
        for h,g in q.groupby('h'):
            z = g[g.y>0]
            v,rows = adjust(z,h,model)
            def loss(f):
                r = z.y/f
                if not (np.isfinite(r)&r.gt(0)).all():
                    raise ValueError('incomplete validation')
                return (r-np.log(r)-1).groupby(z.ticker).mean().mean()
            base,control = loss(z.B),loss(v[0])
            for k in K:
                val = loss(v[k])
                scores.append(dict(branch=branch,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                     base=base,model=val,delta=val-base,names=z.ticker.nunique(),control=control))
            if block==blocks[-1]:
                details.extend(dict(branch=branch,**d) for d in rows)
    return scores,details


@lru_cache(None)
def panels(period):
    return prepare(ENDS[period])


@lru_cache(maxsize=44)
def train(period,b):
    return fit(panels(period),boundary(period,b))


def calculate(base,period,h,n):
    if n==527:
        from .transfer527 import calculate as transfer
        return transfer(base,period,h,n)
    if n==526:
        from .measurement526 import calculate as measured
        return measured(base,period,h,n)
    if n!=525:
        raise ValueError(n)
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B','offset']+SIGNALS],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0][list(K)]
    return forecast(p,v,n)


def execute(n,check):
    path = ROOT/f'early_{n}/validation.csv'
    if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))])!=path.read_bytes():
        raise ValueError('early validation')
    run(n,check,[f'P{k}' for k in K],calculate,'гипотезы о смене личного уровня, после full и 2019')


if __name__=='__main__':
    preflight()
    path = ROOT/'early_525'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
