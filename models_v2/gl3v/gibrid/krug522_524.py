"""K525. Forecast disjoint parts of the same future session."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import memory517 as memory, parts522 as audit
from .krug513_515 import (raw,forecast,source,warmup,run,boundary,ROOT,save,KEY,HS,VAL,K,ENDS)

PARTS = ['boundary','intra','am','mid','pm','outside']
RULES = {0:[('rv','rv')],5:[('boundary','boundary'),('intra','intra')],
         22:[(p,p) for p in PARTS[2:]],63:[('intra','boundary'),('boundary','intra')]}
SIGNALS = ['above_'+c for c in PARTS+['rv']]


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_parts522.py',
                    'tests/gl3v_gibrid/test_component522.py','tests/gl3v_gibrid/test_opening523.py',
                    'tests/gl3v_gibrid/test_index524.py'],check=True)


@lru_cache(None)
def history(end):
    row = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    a = raw(end)
    sha = audit.digest(a[KEY+['rv']])
    days = []
    for t,b in a.groupby('ticker'):
        ref = row.loc[end,t]
        bars = audit.read(t,end)
        if ref.rv_sha!=sha or ref.sha256!=audit.digest(bars):
            raise ValueError('A522 source changed')
        d = audit.decompose(bars)
        if not d.index.equals(pd.Index(b.date)):
            raise ValueError('calendar')
        days.append(d.reset_index().assign(ticker=t))
    return a.merge(pd.concat(days),on=KEY,validate='one_to_one')


def dataset(a):
    x,z = memory.dataset(a)
    x = x.merge(a[KEY+PARTS],on=KEY,validate='one_to_one')
    for cs in [PARTS[:2],PARTS[2:]]:
        if not np.allclose(x[cs].sum(axis=1,min_count=len(cs)),x.rv,atol=1.e-14,rtol=1.e-10):
            raise ValueError('nonadditive parts')
    for name in PARTS+['rv']:
        v = x[name]
        mean = v.groupby(x.ticker).transform(lambda b:b.rolling(22).mean())
        x['above_'+name] = v.gt(mean).astype(float).groupby(x.ticker).shift().where(x.B.notna())
    y = x[KEY+PARTS].rename(columns={'date':'tp'})
    g = z[z.h.gt(0)].merge(y,on=['ticker','tp'],how='left',validate='many_to_one')
    g = g.merge(x[KEY+SIGNALS],on=KEY,validate='many_to_one')
    if g[PARTS+SIGNALS].isna().any(axis=None):
        raise ValueError('missing inputs')
    return x,g,z


def calibrate(index,s,r,j,n):
    # Rows are grouped by name and source state. The prior sums to one.
    w = 2*index+s
    total = np.bincount(w,weights=r,minlength=2*n).reshape(n,2)
    counts = np.bincount(w,minlength=2*n).reshape(n,2)
    center = (total.sum(0)+22/j)/(counts.sum(0)+22)
    return (total+22*center)/(counts+22)


def fit(data,cut):
    x,g,z = data
    names = pd.Index(sorted(x.ticker.unique()))
    pars = memory.parameters(z,cut,names)
    tables = {}
    for h in HS:
        b = g[g.h.eq(h)&g.tp.lt(cut)&~g.drop_train]
        v0 = memory.adjust(b,h,pars)[22].to_numpy()
        ix = names.get_indexer(b.ticker)
        for k,rules in RULES.items():
            for src,dst in rules:
                r = b['y' if dst=='rv' else dst].to_numpy()/v0
                flag = b['above_'+src].to_numpy(int)
                tables[h,k,src] = calibrate(ix,flag,r,len(rules),len(names))
    return pars,names,tables


def adjust(q,h,model):
    pars,names,tables = model
    v0 = memory.adjust(q,h,pars)[22]
    out = pd.DataFrame({'v0':v0})
    details = []
    ix = names.get_indexer(q.ticker)
    if (ix<0).any() or q.loc[q.B.notna(),SIGNALS].isna().any(axis=None):
        raise ValueError('name or state unavailable')
    for k,rules in RULES.items():
        flags = np.stack([q['above_'+s].fillna(0).to_numpy(int) for s,_ in rules])
        r = sum(tables[h,k,src][ix,f] for f,(src,_) in zip(flags,rules))
        out[k] = v0*r
        if k and 'y' in q:
            mixed = flags.min(0)!=flags.max(0)
            for t,ind in q.groupby('ticker').indices.items():
                log = np.log(r[ind]*v0.iloc[ind]/out[0].iloc[ind])
                details.append(dict(h=h,ticker=t,k=k,n=len(ind),up=int((log>1.e-12).sum()),
                    down=int((log< -1.e-12).sum()),mixed=int(mixed[ind].sum())))
    if not (out.loc[q.B.notna()].gt(0)&np.isfinite(out.loc[q.B.notna()])).all(axis=None):
        raise ValueError('invalid forecast')
    return out,details


def validation(branch,engine=None):
    engine = engine or sys.modules[__name__]
    year = VAL[branch]
    data = build(engine,f'{year}-12-31')
    _,a,_ = data
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    scores,details = [],[]
    for block in blocks:
        model = engine.fit(data,block.start_time)
        q = a.loc[(a.date>=block.start_time)&(a.tp<=block.end_time)]
        for h,g in q.groupby('h'):
            z = g[g.y>0]
            v,rows = engine.adjust(z,h,model)
            def loss(f):
                r = z.y/f
                if not (np.isfinite(r)&r.gt(0)).all():
                    raise ValueError('incomplete validation')
                return (r-np.log(r)-1).groupby(z.ticker).mean().mean()
            base,control = loss(z.B),loss(v[0])
            for k in K:
                val = loss(v[k])
                scores.append(dict(branch=branch,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                     base=base,model=val,delta=val-base,names=z.ticker.nunique(),control=control,v0=loss(v['v0'])))
                if f'd{k}' in v:
                    scores[-1]['diagonal'] = loss(v[f'd{k}'])
                if f'u{k}' in v:
                    scores[-1]['unbounded'] = loss(v[f'u{k}'])
            if block==blocks[-1]:
                details.extend(dict(branch=branch,**d) for d in rows)
    return scores,details


@lru_cache(None)
def engine(n):
    if n==524:
        from . import index524
        return index524
    if n==523:
        from . import opening523
        return opening523
    if n!=522:
        raise ValueError(n)
    return sys.modules[__name__]


def build(mod,end):
    return mod.prepare(end) if hasattr(mod,'prepare') else mod.dataset(history(end))


@lru_cache(None)
def panels_data(period,n):
    return build(engine(n),ENDS[period])


@lru_cache(maxsize=44)
def train(period,b,n):
    return engine(n).fit(panels_data(period,n),boundary(period,b))


def calculate(base,period,h,n):
    mod = engine(n)
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels_data(period,n)[0]
    q = p[KEY].merge(x[KEY+['B','offset']+SIGNALS+getattr(mod,'Z',[])],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = mod.adjust(g,h,train(period,b,n))[0][list(K)]
    return forecast(p,v,n)


def execute(n,check):
    path = ROOT/f'early_{n}/validation.csv'
    if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))])!=path.read_bytes():
        raise ValueError('early validation')
    run(n,check,[f'P{k}' for k in K],calculate,'слагаемые одной RV, после full и 2019')


def early(n,validation):
    path = ROOT/f'early_{n}'
    path.mkdir(exist_ok=True)
    for name,pair in zip(['validation','diagnostics'],zip(validation('full'),validation('T2019'))):
        save(path/f'{name}.csv',pd.DataFrame(pair[0]+pair[1]).to_csv(index=False),'--check' in sys.argv)


if __name__=='__main__':
    preflight()
    early(522,validation)
