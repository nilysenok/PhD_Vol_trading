"""K557. Paired RVI and equity profiles. Strictly earlier personal dates."""
import numpy as np
import pandas as pd
from functools import lru_cache
from . import parts522 as audit, rvi470
from . import krug549_551 as mem

KEY = mem.KEY
FIELDS = ['eq_energy','peer_energy','rvi_pos','rvi_neg','tz','tq','tm',
          'zq','zm','qq','mm','lead','common_order','negative_order','older_order']
FEATURES = ['B',*mem.mix.edge.COMMON[:3],*FIELDS]


def equity_grid(bars):
    time = bars.timestamp
    day = time.dt.normalize()
    if not (np.isfinite(bars.close) & bars.close.gt(0)).all() or time.duplicated().any():
        raise ValueError('S02 bars')
    minutes = (time-day).dt.total_seconds()/60
    return bars.assign(day=day, minute=minutes).pivot(
        index='day', columns='minute', values='close').reindex(columns=range(600,1101,10))


def changes(grid):
    x = grid.to_numpy()
    if x.shape[1] != 51 or not grid.index.is_unique or not grid.index.is_monotonic_increasing:
        raise ValueError('grid')
    if not (np.isnan(x) | (np.isfinite(x) & (x>0))).all():
        raise ValueError('close')
    return np.diff(np.log(x), axis=1)


def masses(x):
    total = x.sum(1)
    return total, x/np.where(total>0, total, np.nan)[:,None]


def order(z, q):
    # Exclusive prefixes. A tie contributes neither to positive nor negative order.
    return (np.cumsum(z, axis=1)[:,:-1]*q[:,1:]
            -np.cumsum(q, axis=1)[:,:-1]*z[:,1:]).sum(1)


def profiles(stock, peers, rvi, prior):
    zsum, z = masses(np.maximum(rvi,0.))
    nsum, neg = masses(np.maximum(-rvi,0.))
    _, lag = masses(np.maximum(prior,0.))
    qsum, q = masses(stock**2)
    msum, market = masses(peers**2)
    time = np.arange(1,51)/50
    values = np.column_stack((qsum,msum,zsum,nsum,*[(v*time).sum(1) for v in (z,q,market)],
                              (z*q).sum(1),(z*market).sum(1),(q*q).sum(1),(market*market).sum(1),
                              order(z,q),order(z,market),order(neg,q),order(lag,q)))
    values[~np.isfinite(values).all(1)] = np.nan
    return values


def align(x, rvi, equities):
    tickers = sorted(x.ticker.unique())
    if len(tickers)!=17 or set(tickers)!=set(equities):
        raise ValueError('issuer set')
    dates = pd.Index(sorted(x.date.unique()))
    returns = np.stack([changes(equities[t].reindex(dates)) for t in tickers])
    index = changes(rvi.reindex(dates))
    broken = x.loc[x.broken,'date']
    returns[:,dates.isin(broken)] = np.nan
    result = pd.DataFrame(np.nan,columns=FIELDS,index=x.index)
    for i, t in enumerate(tickers):
        g = x.loc[x.ticker.eq(t)]
        if not g.date.is_monotonic_increasing or g.date.duplicated().any():
            raise ValueError('personal dates')
        loc = dates.get_indexer(g.date)
        d, s = loc[1:-1], loc[:-2]
        peers = returns[np.arange(17)!=i][:,d].mean(0)
        result.loc[g.index[2:],FIELDS] = profiles(returns[i,d],peers,index[d],index[s])
    return result


@lru_cache(None)
def prepare(end):
    x,z,_ = mem.prepare(end)
    rvi,meta = rvi470.read(end)
    rref = pd.read_csv(mem.ROOT/'rvi470/INVENTORY.csv').set_index('end').loc[end]
    if rref.sha256!=meta['sha256'] or len(rvi)!=rref.full:
        raise ValueError('RVI snapshot')
    ref = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    equities, parts = {}, []
    for t, g in x.groupby('ticker'):
        bars = audit.read(t,end)
        if audit.digest(bars)!=ref.loc[(end,t),'sha256']:
            raise ValueError('A522 snapshot')
        equities[t] = equity_grid(bars)
        d = audit.decompose(bars)
        if not d.index.equals(pd.Index(g.date)) or audit.different(d.total.to_numpy(),g.rv.to_numpy()).any():
            raise ValueError('A522 alignment')
        parts.append(d[['boundary','intra']].reset_index().assign(ticker=t))
    x = x.join(align(x,rvi,equities))
    realized = pd.concat(parts).rename(columns={'date':'tp'})
    checked = z[['ticker','tp']].merge(realized,on=['ticker','tp'],how='left',validate='many_to_one')
    for key in ('boundary','intra'):
        np.testing.assert_array_equal(z[key].to_numpy(),checked[key].to_numpy())
    if audit.different(z.boundary+z.intra,z.y).any():
        raise ValueError('parts')
    return x,z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one'),None
