"""K523. Time to recovery relative to the pre-onset average."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import memory517 as memory
from .peers518 import residual,root
from .krug513_515 import raw,forecast,source,boundary,ROOT,save,KEY,HS,VAL,K,ENDS

FIELDS = ['age','repeat','others']


def spell(values,levels,broken):
    age = -2
    base = np.nan
    k = 0
    for v,b,invalid in zip(values,levels,broken):
        pulse = False
        if invalid or not (np.isfinite(v) and v>=0 and np.isfinite(b) and b>0):
            age = -2
        elif age==-2:
            age = -1 if v<=b else -2
        elif age==-1:
            if v>4*b:
                base,age,k = b,0,0
        elif v<=base:
            age = -1
        else:
            age += 1
            if v>4*base:
                pulse = True
                k += 1
        yield age,k if age>=0 else 0,int(pulse)


def dataset(a):
    x,z = memory.dataset(a)
    for t,b in x.groupby('ticker'):
        x.loc[b.index,['current','count4','pulse']] = np.array(list(spell(b.rv,b.B,b.broken)))
    active = x.current.ge(0)
    start = x.current.eq(0).astype(float).where(x.current.ge(-1))
    market = start.groupby(x.date).transform(lambda g:g.sum(min_count=17))
    x['share'] = ((market-start)/16).where(x.current.eq(-1))
    x['rec'] = np.log1p(x.count4).where(active)
    x[FIELDS] = x.groupby('ticker')[['current','rec','share']].shift().to_numpy()
    joined = z[z.h>0].merge(x[KEY+FIELDS],on=KEY,validate='many_to_one')
    return x,joined,z


def risks(x,cut):
    panel = x[x.date<cut]
    pairs = panel[(panel.age>=0)&(panel.current>=-1)]
    counts = pairs.assign(exit=pairs.current.eq(-1).astype(int)).groupby(['ticker','age']).exit.agg(['size','sum'])
    pooled = counts.groupby(level='age').sum()
    prior = pooled['sum']/pooled['size']
    rate = pooled['sum'].sum()/pooled['size'].sum() if len(pooled) else np.nan
    tables,stats = {},[]
    for name,b in panel.groupby('ticker'):
        cell = counts.reindex(pd.MultiIndex.from_product([[name],pooled.index]),fill_value=0)
        e,n = cell['sum'].to_numpy(),cell['size'].to_numpy()
        onset = int(b.current.eq(0).sum())
        censored = int(((b.age>=0)&(b.current==-2)).sum())+int(b.current.iloc[-1]>=0)
        if onset!=e.sum()+censored:
            raise ValueError('inconsistent spell ends')
        stats.append(dict(ticker=name,R=n.sum(),E=e.sum(),starts=onset,repeats=b.pulse.sum(),censored=censored))
        # A spell reaching age j necessarily traverses all smaller ages.
        if not np.array_equal(pooled.index,np.arange(len(pooled))):
            raise ValueError('nonconsecutive ages')
        tables[name] = ((e+22*prior.to_numpy())/(n+22),rate)
    return tables,stats


def survival(ages,h,rates):
    table,rate = rates
    valid = np.isfinite(ages)&(ages>=0)
    out = np.full(len(ages),np.nan)
    if np.isfinite(rate):
        j = ages[valid].astype(int)
        risk = np.r_[table,rate]
        out[valid] = 1.
        for i in range(h+1):
            out[valid] *= 1-risk[np.minimum(j+i,len(table))]
    return out


def features(b,h,table):
    return {5:b.repeat.to_numpy(),22:survival(b.age.to_numpy(),h,table),63:b.others.to_numpy()}


def fit(data,cut):
    x,z,all_labels = data
    pars = memory.parameters(all_labels,cut,np.sort(x.ticker.unique()))
    tables,stats = risks(x,cut)
    models = {}
    tr = z[(z.tp<cut)&~z.drop_train]
    for h in HS:
        g = tr.loc[tr.h==h]
        truth = g.y/memory.adjust(g,h,pars)[22]
        for t,b in g.groupby('ticker'):
            for k,m in features(b,h,tables[t]).items():
                ok = np.isfinite(m)
                r = truth.loc[b.index].to_numpy()[ok]
                a,s,z1 = residual(b.offset.to_numpy()[ok],m[ok],r)
                gamma = root(z1,r) if ok.any() and np.ptp(m[ok])>0 else 0.
                models[h,t,k] = (a,s,gamma,len(r))
    return pars,tables,models,stats


def adjust(q,h,model):
    pars,tables,models,_ = model
    v0 = memory.adjust(q,h,pars)[22]
    out = pd.DataFrame({0:v0,**{k:v0 for k in K}})
    diagnostics = []
    for t,b in q.groupby('ticker'):
        for k,m in features(b,h,tables.get(t,([],np.nan))).items():
            a,s,g,n = models.get((h,t,k),(0.,0.,0.,0))
            shift = np.where(np.isfinite(m),g*(m-a-s*b.offset.to_numpy()),0.)
            out.loc[b.index,k] = v0.loc[b.index]*np.exp(shift)
            diagnostics.append(dict(h=h,ticker=t,k=k,gamma=g,n=n,
                available=int(np.isfinite(m).sum()),changed=int((abs(shift)>1.e-12).sum())))
    if not np.isfinite(out.loc[q.B.notna()].to_numpy()).all():
        raise ValueError('nonfinite spell correction')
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
    return scores,details,[dict(branch=branch,**d) for d in model[-1]]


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
    q = p[KEY].merge(x[KEY+['B','offset']+FIELDS],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0][list(K)]
    return forecast(p,v,n)


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_episode520.py'],check=True)
    path = ROOT/'early_520'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics','spells'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)
