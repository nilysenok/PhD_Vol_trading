"""K517. Three reliability mechanisms, sum prediction on synchronized histories."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug513_515 import (raw,design,labels,posterior,estimate,forecast,source,
                          boundary,ROOT,save,KEY,HS,VAL,K,ENDS,BREAK)


def features(x):
    x = x.copy()
    valid = x.rv.where(~x.broken & x.rv.gt(0))
    x['rho'] = np.nan
    for ix in x.groupby('ticker').indices.values():
        if len(ix)>22:
            w = np.lib.stride_tricks.sliding_window_view(valid.to_numpy()[ix][:-1],22)
            x.loc[ix[22:],'rho'] = np.clip(w.sum(1)**2/(22*(w*w).sum(1)),1/22,1.)
    daily = x.assign(v=valid).pivot(index='date',columns='ticker',values='v')
    state = pd.Series(np.nan,index=daily.index)
    if len(daily)>22:
        window = np.lib.stride_tricks.sliding_window_view(daily.to_numpy()[:-1],22,axis=0)
        good = np.isfinite(window).all(axis=(1,2))
        w = np.ascontiguousarray(window[good])
        m = np.median((w/w.mean(axis=2,keepdims=True)).mean(axis=1),axis=1)
        state.loc[daily.index[22:][good]] = (m>1).astype(float)
    x['S'] = x.date.map(state)
    return x


def dataset(a):
    x = features(design(a))
    pairs = labels(x).merge(x[KEY+['S']],on=KEY,validate='many_to_one')
    return x,pairs


def parameters(a,cut):
    post = posterior(a,5,cut)
    eligible = a.loc[(a.tp<cut)&~a.drop_train]
    half = {}
    for (h,ticker),g in eligible.groupby(['h','ticker']):
        r = g.sort_values('tp').r.to_numpy()
        c = post[1].loc[0,h]
        mid = len(r)//2
        left,right = [(part.sum()+22*c)/(len(part)+22) for part in (r[:mid],r[mid:])]
        half[h,ticker] = min(left,right)/max(left,right) if mid else 0.
    totals = eligible.groupby(['h','S','date']).r.agg(['sum','size'])
    agg = totals[totals['size']==17]['sum'].groupby(level=[0,1]).agg(['sum','size'])
    norms = (agg['sum']+22*17)/(agg['size']+22)
    return post,half,norms


def adjust(q,h,pars,names,u):
    post,half,norms = pars
    a = estimate(q.assign(B=1.),5,post)
    c = post[1].get((0,h),post[0].get(0,1.))
    trust = q.ticker.map({t:half.get((h,t),0.) for t in names})
    total = sum(post[2].get((0,h,t),c) for t in names)
    factor = np.sqrt(q.S.map({s:norms.get((h,s),total) for s in (0,1)}).fillna(total)/total)
    v = q.B*a
    return pd.DataFrame({5:u+q.rho*(v-u),22:q.B*(c+trust*(a-c)),63:v*factor,'control':v})


def validation(branch):
    year = VAL[branch]
    x,a = dataset(raw(f'{year}-12-31'))
    names = sorted(x.ticker.unique())
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    for b in blocks:
        pars = parameters(a,b.start_time)
        q = a.loc[(a.date>=b.start_time)&(a.tp<=b.end_time)].merge(x[KEY+['rho']],on=KEY)
        for h,g in q.groupby('h'):
            v = adjust(g,h,pars,names,g.B)
            z = g[g.y>0]
            def loss(f):
                r = z.y/f.loc[z.index]
                if not (np.isfinite(r)&r.gt(0)).all():
                    raise ValueError('incomplete validation')
                return (r-np.log(r)-1).groupby(z.ticker).mean().mean()
            base = loss(g.B)
            for k in K:
                model = loss(v[k])
                yield dict(branch=branch,block=str(b),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                           base=base,model=model,delta=model-base,names=z.ticker.nunique(),
                           control=loss(v.control))


@lru_cache(None)
def panels(period):
    return dataset(raw(ENDS[period]))


@lru_cache(None)
def train(period,b):
    return parameters(panels(period)[1],boundary(period,b))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B',5,'rho','S']],on=KEY,how='left',validate='one_to_one').assign(h=h)
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    u = p.w*p.f_harj+(1-p.w)*p.L
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        pred = adjust(g,h,train(period,b),sorted(x.ticker.unique()),u.loc[g.index])
        v.loc[g.index] = pred[list(K)]
    return forecast(p,v,n)


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_reliable514.py'],check=True)
    rows = [r for branch in ('full','T2019') for r in validation(branch)]
    path = ROOT/'early_514/validation.csv'
    path.parent.mkdir(exist_ok=True)
    save(path,pd.DataFrame(rows).to_csv(index=False),'--check' in sys.argv)
