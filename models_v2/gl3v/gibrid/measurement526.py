"""K529. Separate predictable contributions of observed price updates."""
import math
from functools import lru_cache
from .krug513_515 import ENDS,boundary,source,forecast
import sys
import pandas as pd
import numpy as np
from . import krug522_524 as core
from .krug522_524 import memory, K, KEY, HS, ROOT, audit

Z = ['s'+str(k)+j for k in K for j in ('N','R')]
NAMES = [c[1:] for c in Z]


def partition(closes,o):
    r = np.log(closes[1:]/closes[:-1])
    n = len(r)
    sq = r*r
    total = math.fsum(sq)
    b = (n+1)//2
    q = math.fsum((r[:n-n%2:2]+r[1::2])**2)
    if n%2:
        q = math.fsum([*(r[:n-1:2]+r[1::2])**2,sq[-1]])
    excess = min(total,max(0.,n*(total-q)/(n-b))) if n>=2 else 0.
    results = [excess,o+(total-excess)]
    moved = closes[2:]!=closes[1:-1]
    for pattern in (closes[2:]==closes[:-2],closes[1:-1]==closes[:-2]):
        mask = np.zeros(n,dtype=bool)
        mask[1:] = moved&pattern
        results.extend([math.fsum(sq[mask]),o+math.fsum(sq[~mask])])
    return results


def parts(bars):
    boundary = audit.decompose(bars).boundary
    days = bars.timestamp.dt.normalize()
    d = {}
    for date,ix in bars.groupby(days).indices.items():
        d[date] = partition(bars.close.to_numpy()[ix],boundary.get(date,0.))
    return pd.DataFrame.from_dict(d,orient='index',columns=NAMES).rename_axis('date')


def dataset(a):
    x,g,z = core.dataset(a)
    for k in K:
        pair = [str(k)+c for c in ('N','R')]
        if (a[pair]<0).any(axis=None) or not np.allclose(a[pair].sum(axis=1,min_count=2),
                                                       a.rv,rtol=1.e-10,atol=1.e-14):
            raise ValueError('partition')
    x = x.merge(a[KEY+NAMES],on=KEY,validate='one_to_one')
    for col in NAMES:
        strength = x[col].groupby(x.ticker).transform(
            lambda p:p.rolling(22).apply(math.fsum,raw=True))
        x['s'+col] = (22*x[col]>strength).astype(float).groupby(x.ticker).shift().where(x.B.notna())
    y = a[KEY+NAMES].rename(columns={'date':'tp'})
    g = g.merge(y,on=['ticker','tp'],validate='many_to_one')
    g = g.merge(x[KEY+Z],on=KEY,validate='many_to_one')
    return x,g,z


def prepare(end):
    a = core.history(end)
    ref = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    pieces = []
    for t,b in a.groupby('ticker'):
        bars = audit.read(t,end)
        if ref.loc[end,t].sha256!=audit.digest(bars):
            raise ValueError('A522 bars')
        p = parts(bars)
        if not p.index.equals(pd.Index(b.date)):
            raise ValueError('A522 dates')
        pieces.append(p.reset_index().assign(ticker=t))
    return dataset(a.merge(pd.concat(pieces),on=KEY,validate='one_to_one'))


def fit(data,cut):
    model = core.fit(data,cut)
    pars,names,_ = model
    _,b,_ = data
    tables = {}
    for h in HS:
        t = b.loc[b.h.eq(h)&b.tp.lt(cut)&~b.drop_train]
        v = memory.adjust(t,h,pars)[22].to_numpy()
        ix = names.get_indexer(t.ticker)
        for k in K:
            parts = [str(k)+p for p in ('N','R')]
            u,r = (t[c].to_numpy()/v for c in parts)
            pi = (u.sum()+.5)/((u+r).sum()+1.)
            for c,y,prior in zip(parts,(u,r),(pi,1-pi)):
                f = t['s'+c].to_numpy(int)
                for flag,w in enumerate((y,prior*t.y.to_numpy()/v)):
                    tables[h,c,flag] = core.calibrate(ix,f,w,1/prior,len(names))
    return model,tables


def adjust(q,h,model):
    core_model,values = model
    pars,names,tables = core_model
    v = memory.adjust(q,h,pars)[22]
    ix = names.get_indexer(q.ticker)
    if (ix<0).any() or q.loc[q.B.notna(),Z+['above_rv']].isna().any(axis=None):
        raise ValueError('name or state unavailable')
    c = tables[h,0,'rv'][ix,q.above_rv.fillna(0).to_numpy(int)]
    out = pd.DataFrame({'v0':v,0:v*c})
    details = []
    for k in K:
        labels = [str(k)+p for p in ('N','R')]
        f,g = (q['s'+col].fillna(0).to_numpy(int) for col in labels)
        for flag,key in enumerate((k,f'd{k}')):
            out[key] = v*sum(values[h,j,flag][ix,s] for j,s in zip(labels,(f,g)))
        if 'y' in q:
            diff = np.log(out[k]/out[f'd{k}']).to_numpy()
            positive = q[labels[0]].gt(0).to_numpy()
            for t,idx in q.groupby('ticker').indices.items():
                details.append(dict(h=h,ticker=t,k=k,n=len(idx),positive=int(positive[idx].sum()),
                    mixed=int((f[idx]!=g[idx]).sum()),up=int((diff[idx]>1.e-12).sum()),
                    down=int((diff[idx]<-1.e-12).sum())))
    z = out.loc[q.B.notna()]
    if not (z.gt(0)&np.isfinite(z)).all(axis=None):
        raise ValueError('invalid forecast')
    return out,details


def validation(branch):
    return core.validation(branch,sys.modules[__name__])


@lru_cache(None)
def panels(period):
    return prepare(ENDS[period])


@lru_cache(maxsize=44)
def train(period,b):
    return fit(panels(period),boundary(period,b))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = panels(period)[0]
    q = p[KEY].merge(x[KEY+['B','offset']+['above_rv']+Z],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        v.loc[g.index] = adjust(g,h,train(period,b))[0][list(K)]
    return forecast(p,v,n)


if __name__=='__main__':
    from .krug525_527 import preflight
    preflight()
    core.early(526,validation)
