"""K538. Separate donor availability, local price groups and lag replication."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug534_536 as settled
from .krug534_536 import flow, KEY, ROOT, day, EXTRA, fit, adjust, FEATURES


def prices(bars,dates):
    minute = bars.timestamp.dt.hour*60+bars.timestamp.dt.minute
    frame = bars[minute.between(600,1100)]
    valid = (frame.open>0)&(frame.close>0)&np.isfinite(frame.open)&np.isfinite(frame.close)
    p = frame[valid].groupby(frame.timestamp[valid].dt.normalize())
    s = np.sign(np.log(p.close.last()/p.open.first())).where(p.size()>=24)
    return s.reindex(dates).to_numpy()


def replicated(b,c):
    return np.where(b*c>0,np.sign(b)*np.minimum(abs(b),abs(c)),0.)


def previous(x):
    return np.concatenate([np.zeros_like(x[:1]),x[:-1]])


def club(sign):
    known = np.isfinite(sign)
    z = np.where(known,sign,0.)
    z = np.where(known,z-z.sum(1,keepdims=True)/known.sum(1,keepdims=True).clip(min=1),0.)
    def prior(a):
        return previous(np.cumsum(a[:,:,None]*a[:,None,:],axis=0))
    return np.maximum(prior(z),0.)/(22+prior(known))


def network(u,e,sign,dates):
    # dimensions d, i, j. e is the index of the actual preceding session of i.
    ok = np.isfinite(u)&(e>=0)
    donors = ok[:,:,None]&ok[:,None,:]&(e[:,:,None]==e[:,None,:])
    i = np.arange(17)
    donors[:,i,i] = False
    n = donors.sum(2)
    donors &= (n>=2)[:,:,None]
    avg = np.where(donors,u[:,None,:],0.).sum(2)/n.clip(min=1)
    v = np.where(donors,u[:,None,:]-avg[:,:,None],0.)
    dispersion = np.sqrt((v**2).sum(2)/n.clip(min=1))
    def signal(a):
        w = np.where(donors,a,0.)
        return (w*v).sum(2)/(1+np.abs(w).sum(2))
    local = signal(club(sign))
    r = np.where(n>=2,u-avg,0.)
    prior = np.where((n>=2)[:,:,None],v[e.clip(min=0),i],0.)
    def slope(parity):
        lag = np.where((dates.month.to_numpy()%2==parity)[:,None,None],prior,0.)
        return np.cumsum(lag*r[:,:,None],axis=0)/(22+np.cumsum(lag**2,axis=0))
    lead = signal(replicated(slope(0),slope(1)))
    data = np.stack([n/16,dispersion,local,lead],axis=2)
    data[n<2] = np.nan
    return data


def pairs(x,g,sign,q):
    if x.duplicated(KEY).any() or not x.groupby('ticker').date.is_monotonic_increasing.all():
        raise ValueError('calendar')
    axis = pd.DatetimeIndex(x.date.unique()).sort_values()
    names = pd.Index(sorted(x.ticker.unique()))
    if len(names)!=17:
        raise ValueError('universe')
    mass = np.abs(g).mean(axis=1)
    u = np.divide(g.mean(axis=1),mass,out=np.zeros_like(mass),where=mass>1.e-12)
    u[~np.isfinite(mass)] = np.nan
    d,i = axis.get_indexer(x.date),names.get_indexer(x.ticker)
    def dense(a,val=np.nan):
        m = np.full((len(axis),len(names)),val)
        m[d,i] = a
        return m
    e = dense(axis.get_indexer(x.groupby('ticker').date.shift()),-1)
    data = network(dense(u),e,dense(sign),axis)
    last = axis.searchsorted(q.date,side='left')-1
    who = names.get_indexer(q.ticker)
    out = data[last,who]
    out[(last<0)|(who<0)] = np.nan
    return out


@lru_cache(None)
def prepare(end):
    x,z,g = settled.profiles(end)
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    manifest = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    sign = np.full(len(x),np.nan)
    for t,b in x.groupby('ticker'):
        bars = flow.read(t,end,ref)
        if day.audit.digest(bars)!=manifest.loc[(end,t),'sha256']:
            raise ValueError('S02 changed')
        sign[b.index] = prices(bars,b.date)
    x = x.copy()
    # The K535 regressions take w and three signals in this order.
    x[FEATURES[3:]] = pairs(x,g,sign,x[KEY])
    return x,z.merge(x[KEY+FEATURES[3:]],on=KEY,validate='many_to_one'),None


def support(year):
    x = prepare(f'{year}-12-31')[0]
    y = x[x.date.dt.year==year]
    return dict(year=year,dates=y.date.nunique(),rows=len(y),available=y.width.notna().sum(),
                **{f'p{k}':y[s].abs().gt(1.e-12).sum()
                   for k,s in zip([5,22,63],FEATURES[4:])})


if __name__=='__main__':
    settled.preflight()
    check = '--check' in sys.argv
    day.early(535,sys.modules[__name__],check)
    path = ROOT/'early_535'
    ref = pd.read_csv(ROOT/'early_534/validation.csv')
    val = pd.read_csv(path/'validation.csv')
    pd.testing.assert_series_equal(ref.control,val.control,check_exact=True)
    day.save(path/'support.csv',pd.DataFrame([support(y) for y in (2016,2018)]).to_csv(index=False),check)
