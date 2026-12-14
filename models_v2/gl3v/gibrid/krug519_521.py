"""K522. Individual memory conditional on path, turnover and slope uncertainty."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import memory517 as memory
from .peers518 import residual,root
from .krug111_113 import DIR,XG
from .krug513_515 import (raw,forecast,source,warmup,run,boundary,ROOT,save,KEY,HS,VAL,K,ENDS)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_path519.py','tests/gl3v_gibrid/test_episode520.py','tests/gl3v_gibrid/test_bounds521.py'],check=True)


def profile(bars,dates):
    if bars.timestamp.duplicated().any():
        raise ValueError('duplicate timestamp')
    t = bars.timestamp
    d = t.dt.normalize()
    slots = pd.to_timedelta(np.arange(600,1101,10),unit='m')
    available = d.isin(dates)&(t-d).isin(slots)
    amount = (bars.close*bars.volume).where(bars.close.gt(0)&bars.volume.ge(0))
    grid = pd.DataFrame(dict(day=d,slot=t-d,u=amount))[available].pivot(
        index='day',columns='slot',values='u').reindex(columns=slots)
    total = grid.sum(axis=1,min_count=51)
    p = grid.loc[np.isfinite(total)&total.gt(0)].div(total,axis=0).dropna()
    deviation = p-p.shift().rolling(22).mean()
    return (deviation**2).sum(axis=1,min_count=51).reindex(dates)


def load_bars(ticker,end):
    path = DIR/f'{ticker}.parquet'
    if not path.resolve().is_relative_to(XG.resolve()) or pd.Timestamp(end)>pd.Timestamp('2026-02-03'):
        raise ValueError('bar scope')
    return pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
        ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],columns=['timestamp','volume','close'])


def dataset(a,end,loader=load_bars):
    x,z = memory.dataset(a)
    if x.date.max()>pd.Timestamp(end):
        raise ValueError('history horizon')
    for t,b in x.groupby('ticker'):
        u = profile(loader(t,end),b.date)
        x.loc[b.index,'dist'] = u.shift().to_numpy()
    step = x.groupby('ticker').rv.diff().groupby(x.ticker).shift()
    x['arrival'] = x.offset.abs()*np.sign(step)
    x['dist'] *= x.offset
    return x,z[z.h>0].merge(x[KEY+['arrival','dist']],on=KEY,validate='many_to_one'),z


def sensitivity(g,c):
    sub = g[g.y.gt(0)]
    logx,logy,q = sub.X.to_numpy(),np.log(sub.y.to_numpy()),sub.quarter.to_numpy()
    if len(np.unique(q))<3 or memory.sums(logx,logy)[1]==0:
        return np.nan
    omitted = []
    for period in np.unique(q):
        keep = q!=period
        moments = memory.sums(logx[keep],logy[keep])
        if not moments[1]:
            return np.nan
        omitted.append(memory.shrink(keep.sum(),moments,c))
    return np.sqrt((len(omitted)-1)*np.var(omitted))


def features(b,s):
    x = s*b.offset.to_numpy()
    ready = np.isfinite(x)
    curve = np.full(len(x),np.nan)
    curve[ready] = np.logaddexp(x[ready],-x[ready])-np.log(2.)
    return {5:curve,22:b.arrival.to_numpy(),63:b.dist.to_numpy()}


def fit(data,cut):
    x,z,all_labels = data
    pars = memory.parameters(all_labels,cut,np.sort(x.ticker.unique()))
    models = {}
    tr = z[(z.tp<cut)&~z.drop_train]
    for h in HS:
        g = tr.loc[tr.h==h]
        truth = g.y/memory.adjust(g,h,pars)[22]
        centers = pars.loc[pars.h==h].set_index('ticker').c
        for t,b in g.groupby('ticker'):
            sd = sensitivity(b,centers[t])
            for k,m in features(b,sd).items():
                ok = np.isfinite(m)
                r = truth.loc[b.index].to_numpy()[ok]
                a,s,z1 = residual(b.offset.to_numpy()[ok],m[ok],r)
                models[h,t,k] = (sd,a,s,root(z1,r),len(r))
    return pars,models


def adjust(q,h,model):
    pars,models = model
    v0 = memory.adjust(q,h,pars)[22]
    out = pd.DataFrame({0:v0,**{k:v0 for k in K}})
    diagnostics = []
    for t,b in q.groupby('ticker'):
        for k in K:
            sd,a,s,g,n = models.get((h,t,k),(np.nan,0.,0.,0.,0))
            m = features(b,sd)[k]
            shift = np.where(np.isfinite(m),g*(m-a-s*b.offset.to_numpy()),0.)
            out.loc[b.index,k] = v0.loc[b.index]*np.exp(shift)
            diagnostics.append(dict(h=h,ticker=t,k=k,gamma=g,n=n,
                available=int(np.isfinite(m).sum()),changed=int((abs(shift)>1.e-12).sum())))
    if not np.isfinite(out.loc[q.B.notna()].to_numpy()).all():
        raise ValueError('Nonfinite personal correction')
    return out,diagnostics


def validation(branch):
    year = VAL[branch]
    data = dataset(raw(f'{year}-12-31'),f'{year}-12-31')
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
    return dataset(raw(ENDS[period]),ENDS[period])


@lru_cache(maxsize=44)
def train(period,b):
    return fit(panels(period),boundary(period,b))


def calculate(base,period,h,n):
    if n==521:
        from .bounds521 import calculate as bounds
        return bounds(base,period,h,n)
    if n==520:
        from .episode520 import calculate as episode
        return episode(base,period,h,n)
    if n!=519:
        raise ValueError(n)
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B','offset','arrival','dist']],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0][list(K)]
    return forecast(p,v,n)


def execute(n,check):
    path = ROOT/f'early_{n}/validation.csv'
    if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))])!=path.read_bytes():
        raise ValueError('early validation')
    run(n,check,[f'P{k}' for k in K],calculate,'личная нелинейность, после full и 2019')


if __name__=='__main__':
    preflight()
    path = ROOT/'early_519'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
