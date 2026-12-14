"""K520. Direct dependence, scalar propagation and sensitivity to missing quarters."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug513_515 import (raw,design,labels,forecast,source,
                          boundary,ROOT,save,KEY,HS,VAL,K,ENDS)


def dataset(a):
    x = design(a)
    x['X'] = np.log(x.groupby('ticker').rv.shift().where(x.B.notna()))
    x['offset'] = x.X-np.log(x.B)
    z = labels(x).merge(x[KEY+['X','offset']],on=KEY,validate='many_to_one')
    one = x.loc[x.B.notna()&x.rv.ge(0)&np.isfinite(x.rv)].copy()
    one = one.assign(h=0,tp=one.date,y=one.rv,drop_train=one.broken,r=one.rv/one.B)
    data = pd.concat([z,one[z.columns]],ignore_index=True)
    data['quarter'] = data.tp.dt.to_period('Q').astype('int64')
    return x,data


def sums(x,y):
    if len(x)<2 or np.ptp(x)<1.e-12 or np.ptp(y)<1.e-12:
        return 0.,0.
    a,b = x-x.mean(),y-y.mean()
    return (a*b).sum(),np.sqrt((a*a).sum()*(b*b).sum())


def shrink(n,moments,c):
    num,den = moments
    if den==0:
        return c
    return (n*np.clip(num/den,-1.,1.)+22*c)/(n+22)


def dependence(g,names,direct):
    values = {}
    moments = {}
    log = g[g.y.gt(0)]
    for t,b in log.groupby('ticker'):
        x,y = b.X.to_numpy(),np.log(b.y.to_numpy())
        values[t] = x,y,b.quarter.to_numpy()
        moments[t] = sums(x,y)
    den = sum(q[1] for q in moments.values())
    c = np.clip(sum(q[0] for q in moments.values())/den,-1.,1.) if den else 0.
    res = {}
    for t in names:
        if t not in values:
            res[t] = (0,0,c,0.,c)
            continue
        x,y,q = values[t]
        periods = np.unique(q)
        d = shrink(len(x),moments[t],c)
        trust = 0.
        if direct and len(periods)>=3 and moments[t][1]>0:
            drop = []
            for block in periods:
                keep = q!=block
                m = sums(x[keep],y[keep])
                if m[1]==0:
                    break
                drop.append(shrink(keep.sum(),m,c))
            else:
                v = (len(drop)-1)*np.var(drop)
                diff = (d-c)**2
                trust = diff/(diff+v) if diff+v else 0.
        res[t] = (len(x),len(periods),c,trust,d)
    return pd.DataFrame.from_dict(res,orient='index',columns=['n','J','c','trust','d']).rename_axis('ticker')


def parameters(a,cut,names):
    train = a.loc[(a.tp<cut)&~a.drop_train]
    one = dependence(train[train.h.eq(0)],names,False)
    tables = []
    for h in HS:
        g = train[train.h.eq(h)]
        tab = dependence(g,names,True)
        tab['h'] = h
        tab['beta5'] = one.d**(h+1)
        tab['beta22'] = tab.d
        tab['beta63'] = tab.c+tab.trust*(tab.d-tab.c)
        tab['beta0'] = 0.
        for k in (*K,0):
            r = g.r/np.exp(g.offset*g.ticker.map(tab[f'beta{k}']))
            if not np.isfinite(r).all():
                raise ValueError('Nonfinite calibration')
            center = (r.sum()+22)/(len(r)+22)
            cell = r.groupby(g.ticker).agg(['sum','size']).reindex(names,fill_value=0)
            tab[f'a{k}'] = (cell['sum']+22*center)/(cell['size']+22)
        tables.append(tab.reset_index())
    return pd.concat(tables,ignore_index=True)


def adjust(q,h,pars):
    b = pars[pars.h.eq(h)].set_index('ticker')
    return pd.DataFrame({k:q.B*q.ticker.map(b[f'a{k}'])*np.exp(q.offset*q.ticker.map(b[f'beta{k}']))
                         for k in (*K,0)})


def validation(branch):
    year = VAL[branch]
    x,a = dataset(raw(f'{year}-12-31'))
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    scores = []
    for block in blocks:
        pars = parameters(a,block.start_time,x.ticker.unique())
        q = a.loc[(a.date>=block.start_time)&(a.tp<=block.end_time)&a.h.gt(0)]
        for h,g in q.groupby('h'):
            z = g[g.y>0]
            v = adjust(z,h,pars)
            def loss(f):
                r = z.y/f
                if not (np.isfinite(r)&r.gt(0)).all():
                    raise ValueError('incomplete validation')
                return (r-np.log(r)-1).groupby(z.ticker).mean().mean()
            base,control = loss(z.B),loss(v[0])
            for k in K:
                model = loss(v[k])
                scores.append(dict(branch=branch,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                     base=base,model=model,delta=model-base,names=z.ticker.nunique(),control=control))
    cols = 'branch h ticker n J c trust beta5 beta22 beta63 a5 a22 a63'.split()
    return scores,pars.assign(branch=branch)[cols].to_dict('records')


@lru_cache(None)
def panels(period):
    return dataset(raw(ENDS[period]))


@lru_cache(None)
def train(period,b):
    x,a = panels(period)
    return parameters(a,boundary(period,b),x.ticker.unique())


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B','offset']],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[list(K)]
    return forecast(p,v,n)


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_memory517.py'],check=True)
    path = ROOT/'early_517'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
