"""K531. Calendar of realized targets and personal QLIKE scales."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import parts522 as audit
from .krug513_515 import (raw,design,labels,forecast,source,warmup,run,boundary,
                          ROOT,save,KEY,HS,VAL,K,ENDS)
from .krug522_524 import validation


def preflight():
    paths = ['pool513','day528','projection529','flow530']
    subprocess.run([sys.executable,'-m','pytest','-q',
        *[f'tests/gl3v_gibrid/test_{p}.py' for p in paths]],check=True)


@lru_cache(None)
def prepare(end):
    a = raw(end)
    ref = pd.read_csv(audit.OUT/'sources.csv')
    if set(ref.loc[ref.end.eq(end),'rv_sha'])!={audit.digest(a[KEY+['rv']])}:
        raise ValueError('A522 RV snapshot')
    x = design(a)
    return x,labels(x),None


def factors(r,trace=None):
    if r.shape[1]!=17 or (r<0).any() or np.isinf(r).any():
        raise ValueError('panel')
    valid = np.isfinite(r)
    n = valid.sum(0)
    count = valid.sum(1)
    x = np.where(valid,r,0.)
    total = x.sum(0)
    c = (total.sum()+17)/(n.sum()+17)
    personal = (total+17*c)/(n+17)
    days = x[(count==17)&(x.sum(1)>0)]
    share = c*((days/days.mean(1,keepdims=True)).sum(0)+17)/(len(days)+17)
    a = personal
    for _ in range(32):
        d = ((x/a).sum(1)+17)/(count+17)
        a = ((x/d[:,None]).sum(0)+17*c)/(n+17)
        if trace is not None:
            trace.append((a,d))
    mean = total/np.maximum(n,1)
    v = np.where(valid,(x-mean)**2,0.).sum(0)/np.maximum(n,1)**2
    w = (np.minimum(v[:,None],v)+1e-12)/(np.maximum(v[:,None],v)+1e-12)
    w *= (n[:,None]>=2)&(n>=2)
    np.fill_diagonal(w,0.)
    m = np.divide(w@personal,w.sum(1),out=np.full(17,c),where=w.sum(1)>0)
    return pd.DataFrame({'n':n,'common':c,'personal':personal,5:share,22:a,
                         63:(total+17*m)/(n+17)})


def fit(data,cut):
    x,z,_ = data
    names = pd.Index(sorted(x.ticker.unique()),name='ticker')
    tr = z[(z.tp<cut)&~z.drop_train]
    result = {}
    for h in HS:
        r = tr[tr.h==h].pivot(index='tp',columns='ticker',values='r').reindex(columns=names)
        result[h] = factors(r.to_numpy()).set_axis(names)
    return result


def adjust(q,h,model):
    stat = model[h]
    def estimate(col):
        return q.B*q.ticker.map(stat[col])
    control = estimate('common')
    v = pd.DataFrame({0:control,'v0':control})
    details = []
    for k in K:
        v[k] = estimate(k)
        v[f'd{k}'] = estimate('personal')
        for t,g in q.groupby('ticker'):
            r = stat.loc[t]
            details.append(dict(h=h,ticker=t,k=k,n=int(r.n),common=r.common,personal=r.personal,
                factor=r[k],changed=len(g)*int(abs(np.log(r[k]/r.common))>1.e-12)))
    return v,details


def decompose(q,v):
    if q.ticker.nunique()!=17:
        raise ValueError('M17')
    w = 1/(17*q.groupby('ticker').y.transform('size'))
    z = q.y/v
    m = (w*z).groupby(q.tp).transform('sum')/w.groupby(q.tp).transform('sum')
    def score(a):
        if not (np.isfinite(a)&(a>0)).all():
            raise ValueError('invalid ratio')
        return (w*(a-np.log(a)-1)).sum()
    market,personal,total = score(m),score(z/m),score(z)
    np.testing.assert_allclose(market+personal,total,rtol=1.e-12,atol=1.e-14)
    return dict(market=market,personal=personal,total=total)


def components(branch,engine):
    year = VAL[branch]
    data = engine.prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = engine.fit(data,cut)
    z = data[1]
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        v = engine.adjust(g,h,model)[0]
        for rule,col in [('C',0),('I','d5'),*[(f'P{k}',k) for k in K]]:
            yield dict(branch=branch,h=h,rule=rule,**decompose(g,v[col]))


def early(n,engine,check):
    preflight()
    path = ROOT/f'early_{n}'
    path.mkdir(exist_ok=True)
    branches = ('full','T2019')
    results = [validation(b,engine) for b in branches]
    for name,pair in zip(['validation','diagnostics'],zip(*results)):
        table = pd.DataFrame(pair[0]+pair[1])
        if 'unbounded' in table:
            u = table[['branch','block','h','k']].assign(loss=table.pop('unbounded'))
            save(path/'unbounded.csv',u.to_csv(index=False),check)
        save(path/f'{name}.csv',table.to_csv(index=False),check)
    rows = [r for b in branches for r in components(b,engine)]
    save(path/'decomposition.csv',pd.DataFrame(rows).to_csv(index=False),check)


@lru_cache(None)
def engine(n):
    if n==530:
        from . import flow530
        return flow530
    if n==529:
        from . import projection529
        return projection529
    if n!=528:
        raise ValueError(n)
    return sys.modules[__name__]


@lru_cache(maxsize=48)
def train(n,period,b):
    e = engine(n)
    return e.fit(e.prepare(ENDS[period]),boundary(period,b))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    e = engine(n)
    x = e.prepare(ENDS[period])[0]
    q = p[KEY].merge(x[KEY+getattr(e,'FEATURES',['B'])],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = e.adjust(g,h,train(n,period,b))[0][list(K)]
    if not (np.isfinite(v[q.B.notna()])&v[q.B.notna()].gt(0)).all(axis=None):
        raise ValueError('invalid forecast')
    return forecast(p,v,n)


def execute(n,check):
    for name in ('validation.csv','diagnostics.csv','decomposition.csv','DECISION.md',*getattr(engine(n),'EXTRA',())):
        path = ROOT/f'early_{n}'/name
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))])!=path.read_bytes():
            raise ValueError('early validation')
    run(n,check,[f'P{k}' for k in K],calculate,'личная и рыночная шкала, после full и 2019')


if __name__=='__main__':
    early(528,engine(528),'--check' in sys.argv)
