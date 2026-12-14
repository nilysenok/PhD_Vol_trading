"""K521. Peer increment at a frozen individual prediction."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import memory517 as memory
from .krug513_515 import (raw,forecast,source,boundary,ROOT,save,KEY,HS,VAL,K,ENDS)


def dataset(a):
    x,z = memory.dataset(a)
    x['d'] = x.groupby('ticker').date.shift()
    # Last raw observation has no next origin; compute from the same trailing window.
    v = x.rv.where((x.rv>0)&np.isfinite(x.rv)&~x.broken)
    mean = v.groupby(x.ticker).transform(lambda b:b.rolling(22).mean())
    x['u'] = np.log(v)-np.log(mean)
    wide = x.pivot(index='date',columns='ticker',values='u')
    x['ix'] = wide.index.get_indexer(x.d)
    z = z[z.h.gt(0)].merge(x[KEY+['ix']],on=KEY,validate='many_to_one')
    return x,z,wide


def corr(x,y):
    # x matrix, y vector.
    a,b = x-x.mean(0),y-y.mean()
    sd = np.sqrt((a*a).mean(0))
    scale = np.sqrt((b*b).mean())
    out = np.zeros(x.shape[1])
    if scale>1.e-12:
        np.divide((a*b[:,None]).mean(0),sd*scale,out=out,where=sd>1.e-12)
    return out.clip(-1,1)


def partial(x,y):
    a,b = x-x.mean(0),y-y.mean()
    den = (b*b).sum()
    return a-b[:,None]*((a*b[:,None]).sum(0)/den) if den>1.e-24*len(b) else a


def graphs(wide,cut):
    panel = wide.to_numpy()
    names = wide.columns
    n = wide.index.searchsorted(cut)
    past = panel[:n]
    ok = np.isfinite(past).all(1)
    ready = np.isfinite(panel).all(1)
    signals = {}
    for j,t in enumerate(names):
        others = np.delete(panel,j,axis=1)
        full = np.full((len(panel)+1,3),np.nan)
        full[:-1,0] = np.median(others,axis=1)
        # Lead weights are computed below from consecutive personal rows.
        if ok.sum()>=22:
            w = corr(others[:n][ok],past[ok,j])
            if abs(w).sum()>1.e-12:
                full[:-1,1] = (others*(w/abs(w).sum())).sum(1)
        full[:-1][~ready] = np.nan
        signals[t] = full
    return signals


def lead(x,wide,cut,signals):
    before = x.loc[x.date<cut]
    for j,(t,g) in enumerate(before.groupby('ticker',sort=True)):
        if t!=wide.columns[j]:
            raise ValueError('ticker alignment')
        last = g.ix.to_numpy()
        panel = wide.to_numpy()[last]
        ok = (last>=0)&np.isfinite(panel).all(1)&np.isfinite(g.u.to_numpy())
        if ok.sum()<22:
            continue
        own = panel[ok,j]
        target = g.u.to_numpy()[ok,None]
        oth = np.delete(panel[ok],j,axis=1)
        residual = partial(np.column_stack([oth,target]),own)
        w = corr(residual[:,:-1],residual[:,-1])
        if abs(w).sum()>1.e-12:
            m = (np.delete(wide.to_numpy(),j,axis=1)*(w/abs(w).sum())).sum(1)
            signals[t][:-1,2] = np.where(np.isfinite(signals[t][:-1,0]),m,np.nan)


def residual(x,m,r):
    total = r.sum()
    if not total:
        return 0.,0.,m
    xm,mm = (r*x).sum()/total,(r*m).sum()/total
    v = (r*(x-xm)**2).sum()
    slope = (r*(x-xm)*(m-mm)).sum()/v if v>total*1.e-24 else 0.
    a = mm-slope*xm
    return a,slope,m-a-slope*x


def root(z,r):
    if len(z)<22 or not r.sum():
        return 0.
    def score(g):
        with np.errstate(over='raise',invalid='raise'):
            return (z*(1-r*np.exp(-g*z))).sum()+22*g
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


def fit(data,cut):
    x,z,wide = data
    # Rebuild h=0 pairs for the K520 parameters.
    one = x.loc[x.B.notna()&x.rv.ge(0)&np.isfinite(x.rv)].copy()
    one = one.assign(h=0,tp=one.date,y=one.rv,drop_train=one.broken,r=one.rv/one.B,
                     quarter=one.date.dt.to_period('Q').astype('int64'))
    pars = memory.parameters(pd.concat([z,one[z.columns]],ignore_index=True),cut,wide.columns)
    signals = graphs(wide,cut)
    lead(x,wide,cut,signals)
    models = {}
    tr = z[(z.tp<cut)&~z.drop_train]
    for h in HS:
        g = tr.loc[tr.h==h]
        truth = g.y/memory.adjust(g,h,pars)[22]
        for t,b in g.groupby('ticker'):
            features = signals[t][b.ix.to_numpy()]
            for i,k in enumerate(K):
                m = features[:,i]
                ok = np.isfinite(m)
                r = truth.loc[b.index].to_numpy()[ok]
                a,s,z1 = residual(b.offset.to_numpy()[ok],m[ok],r)
                models[h,t,k] = (a,s,root(z1,r),len(r))
    return pars,signals,models


def adjust(q,h,model):
    pars,signals,models = model
    v0 = memory.adjust(q,h,pars)[22]
    out = pd.DataFrame({0:v0,**{k:v0 for k in K}})
    diagnostics = []
    for t,b in q.groupby('ticker'):
        for i,k in enumerate(K):
            a,s,g,n = models.get((h,t,k),(0.,0.,0.,0))
            m = signals[t][b.ix.to_numpy(),i]
            shift = np.where(np.isfinite(m),g*(m-a-s*b.offset.to_numpy()),0.)
            out.loc[b.index,k] = v0.loc[b.index]*np.exp(shift)
            diagnostics.append(dict(h=h,ticker=t,k=k,gamma=g,n=n,
                available=int(np.isfinite(m).sum()),changed=int((abs(shift)>1.e-12).sum())))
    if not np.isfinite(out.loc[q.B.notna()].to_numpy()).all():
        raise ValueError('Nonfinite peer correction')
    return out,diagnostics


def validation(branch):
    year = VAL[branch]
    data = dataset(raw(f'{year}-12-31'))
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
    return dataset(raw(ENDS[period]))


@lru_cache(maxsize=44)
def train(period,b):
    return fit(panels(period),boundary(period,b))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B','offset','ix']],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0][list(K)]
    return forecast(p,v,n)


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_peers518.py'],check=True)
    path = ROOT/'early_518'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
