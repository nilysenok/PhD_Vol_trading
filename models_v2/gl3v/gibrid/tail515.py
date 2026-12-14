"""K518. Three conditional tail estimators on personal calendars."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug513_515 import (raw,design,labels,posterior,estimate,forecast,source,
                          boundary,ROOT,save,KEY,HS,VAL,K,ENDS)


def dataset(a):
    x = design(a)
    z = labels(x)
    z['event'] = (z.r>4).astype(float)
    eligible = z.loc[~z.drop_train]
    events = eligible.loc[eligible.event.eq(1)]
    for h in HS:
        col = f'age{h}'
        x[col] = np.nan
        for t,g in x.groupby('ticker'):
            d = g.date.to_numpy()
            tp = events.loc[(events.h==h)&(events.ticker==t),'tp'].to_numpy()
            pos = np.searchsorted(d,tp)
            last = np.searchsorted(pos,np.arange(len(g)),side='left')
            x.loc[g.index,col] = np.arange(len(g))-np.r_[np.nan,pos][last]-1
    z = z.merge(x[KEY+[f'age{h}' for h in HS]],on=KEY,validate='many_to_one')
    z['age'] = np.select([z.h==h for h in HS],[z[f'age{h}'] for h in HS])
    return x,z


def magnitude(g):
    means = g.groupby('tp').r.mean()-4
    if means.empty:
        return 0.,0.,0.
    block = means.groupby(means.index.to_period('Q')).agg(['size','mean'])
    w = block['size']/(1+block['size'])
    mstar = np.average(block['mean'],weights=w)
    if len(w)==1:
        return means.mean(),mstar,mstar
    total = (w*block['mean']).sum()
    loo = (total-w*block['mean'])/(w.sum()-w)
    return means.mean(),mstar,(loo-mstar).abs().max()


def hierarchy(g,col,d):
    daily = g.groupby('tp')[col].mean()
    top = (daily.sum()+22*d)/(len(daily)+22)
    avg = g.groupby(['h','tp'])[col].mean().groupby(level=0).agg(['sum','size'])
    center = ((avg['sum']+22*top)/(avg['size']+22)).reindex(HS,fill_value=top)
    leaf = g.groupby(['h','ticker'])[col].agg(['sum','size'])
    value = (leaf['sum']+22*center.reindex(leaf.index.get_level_values(0)).to_numpy())/(leaf['size']+22)
    return center,value


def parameters(a,cut):
    g = a[(a.tp<cut)&~a.drop_train].copy()
    g['Z'] = g.r.clip(upper=4)
    joint = g.groupby(['tp','h']).event
    types = np.where(joint.transform('size')<17,0,np.where(joint.transform('sum')==1,1,2))
    for j in range(3):
        g[f'c{j}'] = (types==j)*g.event
    coef = {name:hierarchy(g,name,float(name=='Z')) for name in ['Z','event','c0','c1','c2']}
    stats = {}
    for h in HS:
        ex = g.loc[(g.h==h)&g.event.eq(1)]
        m,ms,sens = magnitude(ex)
        bytype = [magnitude(ex.loc[ex[f'c{j}']==1])[0] if ex[f'c{j}'].any() else m for j in range(3)]
        stats[h] = m,ms,sens,bytype
    train = {key:(np.log1p(group.age.to_numpy()),group.event.to_numpy())
             for key,group in g.loc[g.age.notna()].groupby(['h','ticker'])}
    return coef,stats,train


def adjust(q,h,pars):
    coef,stats,train = pars
    m,ms,sens,bytype = stats[h]
    def lookup(name):
        center,value = coef[name]
        return q.ticker.map({t:value.get((h,t),center[h]) for t in q.ticker.unique()})
    z = lookup('Z')
    pr = lookup('event')
    lag = pr.copy()
    center = coef['event'][0][h]
    for t,g in q.loc[q.age.notna()].groupby('ticker'):
        a,i = train.get((h,t),(np.array([]),np.array([])))
        u = np.log1p(g.age.to_numpy())
        w = 1/(1+np.abs(u[:,None]-a))
        lag.loc[g.index] = ((w*i).sum(axis=1)+22*center)/(w.sum(axis=1)+22)
    pt = [lookup(f'c{j}') for j in range(3)]
    p = sum(pt)
    tail = sum(prob*size for prob,size in zip(pt,bytype))
    out = pd.DataFrame({5:q.B*(z+tail),22:q.B*(z+m*lag),63:q.B*(z+ms*pr)})
    return out,[(p,tail.div(p.where(p>0)).fillna(m)),(lag,m),(pr,ms)]


def validation(branch):
    year = VAL[branch]
    x,a = dataset(raw(f'{year}-12-31'))
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    scores,calibration = [],[]
    for b in blocks:
        pars = parameters(a,b.start_time)
        control = posterior(a,5,b.start_time)
        q = a.loc[(a.date>=b.start_time)&(a.tp<=b.end_time)]
        for h,g in q.groupby('h'):
            v,aux = adjust(g,h,pars)
            z = g[g.y>0]
            def loss(f):
                r = z.y/f.loc[z.index]
                if not (np.isfinite(r)&r.gt(0)).all():
                    raise ValueError('incomplete validation')
                return (r-np.log(r)-1).groupby(z.ticker).mean().mean()
            base = loss(g.B)
            for k,(prob,size) in zip(K,aux):
                model = loss(v[k])
                scores.append(dict(branch=branch,block=str(b),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                           base=base,model=model,delta=model-base,names=z.ticker.nunique(),
                           control=loss(estimate(g,5,control))))
                if b==blocks[-1]:
                    m,ms,sens,_ = pars[1][h]
                    err = (g.r-4-size).abs()
                    calibration.append(dict(branch=branch,h=h,k=k,n=len(g),events=int(g.event.sum()),
                        prob=prob.mean(),rate=g.event.mean(),brier=((g.event-prob)**2).mean(),
                        mae=err[g.event.eq(1)].mean(),m=m,mstar=ms,sensitivity=sens))
    return scores,calibration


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
    q = p[KEY].merge(x[KEY+['B',f'age{h}']],on=KEY,how='left',validate='one_to_one')
    q['age'] = q[f'age{h}']
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0]
    return forecast(p,v,n)


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_tail515.py'],check=True)
    path = ROOT/'early_515'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','calibration'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
