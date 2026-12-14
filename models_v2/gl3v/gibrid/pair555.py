"""K558. Use common observed intervals on the fixed clock of one stock."""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import lead554 as old, krug549_551 as mem

KEY = mem.KEY
FIELDS = ['eq_energy','rvi_pos','rvi_neg','pair_share','mask_time','mask_second',
          'tz','zz_time','tq','qq_time','zq','qq','down_share','tv','vv_time',
          'lead','lag_order','negative_order','gap_order','gap_lag','dir_order','dir_lag']
FEATURES = ['B',*mem.mix.edge.COMMON[:3],*FIELDS]
CLOCK = np.arange(1,51)/50.


def quadratic(z,q):
    # For each b sum the positive squared distances from points a<b.
    def before(u):
        s,t = CLOCK[:-1], CLOCK[1:]
        p = u[:,:-1]
        return (np.cumsum(p,1)*t**2 - 2*t*np.cumsum(p*s,1) + np.cumsum(p*s**2,1))
    return (q[:,1:]*before(z)-z[:,1:]*before(q)).sum(1)


def profiles(stock,rvi,prior):
    if stock.shape != rvi.shape or stock.shape != prior.shape or stock.shape[1]!=50:
        raise ValueError('clock')
    m = np.isfinite(stock)
    count = m.sum(1)
    active = (count>=2)&np.isfinite(rvi).all(1)&np.isfinite(prior).all(1)
    # Zero integration weight outside M. No price or return is imputed.
    qs,q = old.masses(np.where(m,stock**2,0.))
    zs,z = old.masses(np.where(m,np.maximum(rvi,0.),0.))
    ns,n = old.masses(np.where(m,np.maximum(-rvi,0.),0.))
    _,p = old.masses(np.where(m,np.maximum(prior,0.),0.))
    _,uni = old.masses(m.astype(float))
    down = stock<0.
    share = (q*down).sum(1)
    share[~(stock>0).any(1)] = 1.
    v = q*(down-share[:,None])
    def moments(u):
        return (u*CLOCK).sum(1),(u*CLOCK**2).sum(1)
    out = np.column_stack((qs,zs,ns,count/50.,*moments(uni),*moments(z),*moments(q),
                           (z*q).sum(1),(q*q).sum(1),share,*moments(v),
                           old.order(z,q),old.order(p,q),old.order(n,q),
                           quadratic(z,q),quadratic(p,q),old.order(z,v),old.order(p,v)))
    out[~active|~np.isfinite(out).all(1)] = np.nan
    return out


def align(x,rvi,equities):
    if not x.index.is_unique or set(x.ticker.unique())!=set(equities) or len(equities)!=17:
        raise ValueError('panel')
    result = pd.DataFrame(np.nan,columns=FIELDS,index=x.index)
    for name,g in x.groupby('ticker'):
        if not g.date.is_monotonic_increasing or g.date.duplicated().any():
            raise ValueError('dates')
        stock = old.changes(equities[name].reindex(g.date))
        stock[g.broken.to_numpy()] = np.nan
        index = old.changes(rvi.reindex(g.date))
        result.loc[g.index[2:],FIELDS] = profiles(stock[1:-1],index[1:-1],index[:-2])
    return result


@lru_cache(None)
def prepare(end):
    x,z,_ = mem.prepare(end)
    rvi,meta = old.rvi470.read(end)
    ref = pd.read_csv(mem.ROOT/'rvi470/INVENTORY.csv').set_index('end').loc[end]
    if ref.sha256!=meta['sha256'] or len(rvi)!=ref.full:
        raise ValueError('RVI snapshot')
    source = pd.read_csv(old.audit.OUT/'sources.csv').set_index(['end','ticker'])
    equities = {}
    for t,g in x.groupby('ticker'):
        bars = old.audit.read(t,end)
        if old.audit.digest(bars)!=source.loc[(end,t),'sha256']:
            raise ValueError('A522 snapshot')
        d = old.audit.decompose(bars)
        if not d.index.equals(pd.Index(g.date)) or old.audit.different(d.total.to_numpy(),g.rv.to_numpy()).any():
            raise ValueError('A522 alignment')
        equities[t] = old.equity_grid(bars)
    x = x.join(align(x,rvi,equities))
    return x,z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one'),None
