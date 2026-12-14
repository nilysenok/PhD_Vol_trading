"""K540. Chance-adjusted peer participation on the completed union calendar."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import krug534_536 as settled, mark533 as mark
from .krug531_533 import warmup, execute, KEY, ROOT, day
from .clock532 import fit, adjust, FEATURES

EXTRA = ('support.csv',)
COLUMNS = FEATURES[3:]+['observed','expected']


def preflight():
    paths = ['pool513','day528','flow530','mark533','clock532','settled534','chance537','depth538','phase539']
    subprocess.run([sys.executable,'-m','pytest','-q',
        *[f'tests/gl3v_gibrid/test_{p}.py' for p in paths]],check=True)


def flag(values):
    return np.array([0.,1.,1.,1.,np.nan])[mark.event(values)[1]]


def historical(j,u):
    valid = np.isfinite(j)&np.isfinite(u)
    def earlier(a):
        return np.cumsum(a,axis=0)-a
    denom = 2+earlier(valid.astype(int))
    return [(1+earlier(np.where(valid,x,0.)))/denom for x in (j,u)]


def chance(j,u):
    if j.shape!=u.shape or j.ndim!=2 or j.shape[1]!=17:
        raise ValueError('universe')
    p,q = historical(j,u)
    donors = (np.isfinite(j)&np.isfinite(u))[:,None,:]&~np.eye(17,dtype=bool)
    n = donors.sum(axis=2)
    observed = (donors&(j[:,None,:]==1)).any(axis=2)
    expected = 1-np.where(donors,1-p[:,None,:],1.).prod(2)
    r = np.where(donors,(j-p)[:,None,:],0.)
    v = np.where(donors,(u-q)[:,None,:],0.)
    # Each unordered pair enters twice in the square of the sum.
    pair = (r.sum(2)**2-(r*r).sum(2))/2
    scale = np.sqrt(np.maximum(n*(n-1)/2,1))
    result = np.stack((n/16,observed-expected,pair/scale,
                       (r*v).sum(2)/np.sqrt(n.clip(min=1)),observed,expected),axis=2)
    result[n<2] = np.nan
    return result


def signals(x,move,requests):
    names = pd.Index(sorted(x.ticker.unique()))
    axis = pd.DatetimeIndex(x.date.unique()).sort_values()
    if x.duplicated(KEY).any() or len(names)!=17 or not x.groupby('ticker').date.is_monotonic_increasing.all():
        raise ValueError('calendar')
    j = np.full((len(axis),17),np.nan)
    u = j.copy()
    for i,t in enumerate(names):
        b = x.ticker.eq(t).to_numpy()
        part = x[b]
        ix = axis.get_indexer(part.date)
        j[ix,i] = flag(move[b])
        rv = part.rv.where(~part.broken&part.rv.gt(0)&np.isfinite(part.rv))
        u[ix,i] = flag(rv)
    row = axis.searchsorted(requests.date,side='left')-1
    who = names.get_indexer(requests.ticker)
    data = chance(j,u)
    out = np.full((len(requests),len(COLUMNS)),np.nan)
    ok = (row>=0)&(who>=0)
    out[ok] = data[row[ok],who[ok]]
    return out


@lru_cache(None)
def prepare(end):
    x,z,g = settled.profiles(end)
    x = x.copy()
    # First four columns follow the shared two-stage regression interface.
    x[COLUMNS] = signals(x,np.abs(g).mean(1),x[KEY])
    return x,z.merge(x[KEY+FEATURES[3:]],on=KEY,validate='many_to_one'),None


def support(year):
    x = prepare(f'{year}-12-31')[0]
    y = x[x.date.dt.year==year]
    return dict(year=year,dates=y.date.nunique(),rows=len(y),available=y.width.notna().sum(),
                **{f'p{k}':y[s].abs().gt(1.e-12).sum()
                   for k,s in zip([5,22,63],FEATURES[4:])},
                observed=y.observed.mean(),expected=y.expected.mean())


def early(n,engine,summary,check):
    preflight()
    day.early(n,engine,check)
    path = ROOT/f'early_{n}'
    pd.testing.assert_series_equal(pd.read_csv(path/'validation.csv').control,
        pd.read_csv(ROOT/'early_534/validation.csv').control,check_exact=True)
    day.save(path/'support.csv',pd.DataFrame([summary(y) for y in (2016,2018)]).to_csv(index=False),check)


if __name__=='__main__':
    early(537,sys.modules[__name__],support,'--check' in sys.argv)
