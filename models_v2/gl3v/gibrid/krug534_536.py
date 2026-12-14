"""K537. Process each completed date once, independently of queries."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import krug531_533 as spell, clock532 as clock
from .krug531_533 import warmup, execute, KEY, ROOT, flow, day
from .clock532 import fit, adjust, FEATURES

EXTRA = ('support.csv',)


def preflight():
    spell.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_settled534.py','tests/gl3v_gibrid/test_pairs535.py','tests/gl3v_gibrid/test_mass536.py'],check=True)


def settled(raw,g,queries):
    """g at row d compares d and its own predecessor e, with no shift."""
    if raw.duplicated(KEY).any() or not raw.date.groupby(raw.ticker).apply(
            lambda a:a.is_monotonic_increasing).all():
        raise ValueError('invalid session axis')
    mass = np.abs(g).mean(1)
    z = np.divide(g,mass[:,None],out=np.zeros_like(g),where=mass[:,None]>1.e-12)
    dates = pd.DatetimeIndex(raw.date.unique()).sort_values()
    names = pd.Index(sorted(raw.ticker.unique()))
    out = np.full((len(queries),4),np.nan)
    if len(names)<17:
        return out
    if len(names)!=17:
        raise ValueError('universe')
    panel = raw[KEY].reset_index(drop=True).assign(row=np.arange(len(raw)),m=mass)
    by = panel.groupby('ticker')
    a = by.m.transform(spell.shifted_state)
    prior = by.date.shift()
    # Do not compress time by removing incomplete dates before the as-of join.
    rows = panel.pivot(index='date',columns='ticker',values='row').reindex(
        index=dates,columns=names).to_numpy()
    d = np.flatnonzero(np.isfinite(rows).all(1))
    ids = rows[d].astype(int)
    e = dates.get_indexer(prior).reshape(-1)[ids]
    ok = (e==e[:,:1]).all(1)&(e[:,0]>=0)&np.isfinite(a.to_numpy()[ids]).all(1)
    if not ok.any():
        return out
    d,ids,e = d[ok],ids[ok],e[ok,0]
    consecutive = e==np.r_[-1,d[:-1]]
    signals = clock.network(z[ids],a.to_numpy()[ids],consecutive)
    lookup = np.full(len(dates)+1,-1,dtype=int)
    lookup[d] = np.arange(len(d))
    ix = lookup[dates.searchsorted(queries.date,side='left')-1]
    who = names.get_indexer(queries.ticker)
    valid = (ix>=0)&(who>=0)
    out[valid] = signals[ix[valid],who[valid]]
    return out


@lru_cache(None)
def profiles(end):
    x,z = spell.checked(end)
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    manifest = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    g = np.empty((len(x),50))
    for t,b in x.groupby('ticker'):
        bars = flow.read(t,end,ref)
        if day.audit.digest(bars)!=manifest.loc[(end,t),'sha256']:
            raise ValueError('input changed')
        # Padding is a storage slot for the final lag, never an actual date.
        grid = pd.DatetimeIndex([*b.date,pd.NaT])
        v = clock.vectors(bars,grid)[1:]
        np.testing.assert_allclose(np.abs(v[:-1]).mean(1),b.transport.iloc[1:],
                                   rtol=1.e-13,atol=1.e-14)
        g[b.index] = v
    return x,z,g


@lru_cache(None)
def prepare(end):
    x,z,g = profiles(end)
    x = x.copy()
    x[FEATURES[3:]] = settled(x,g,x[KEY])
    return x,z.merge(x[KEY+FEATURES[3:]],on=KEY,validate='many_to_one'),None


def support(year):
    x = prepare(f'{year}-12-31')[0]
    y = x[x.date.dt.year==year]
    flag = y.width.notna().groupby(y.date)
    assert flag.all().equals(flag.any())
    return dict(year=year,dates=y.date.nunique(),available=int(flag.all().sum()))


if __name__=='__main__':
    preflight()
    check = '--check' in sys.argv
    day.early(534,sys.modules[__name__],check)
    path = ROOT/'early_534'
    ref = pd.read_csv(ROOT/'early_532/validation.csv')
    val = pd.read_csv(path/'validation.csv')
    pd.testing.assert_series_equal(ref.control,val.control,check_exact=True)
    day.save(path/'support.csv',pd.DataFrame([support(y) for y in (2016,2018)]).to_csv(index=False),check)
