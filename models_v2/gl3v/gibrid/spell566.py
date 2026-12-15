"""K569. Personal episodes and strictly completed breadth, at observation date u."""
import numpy as np
import pandas as pd
from .krug513_515 import BREAK, KEY

SHARED = ['age_log','m_start','m_end','m_spell','p_spell','x_spell']
W = {5:SHARED,22:['origin_rate','m_origin','entry_rate','m_variance','m_end','p_origin'],
     63:SHARED+['dx_mean','m_inside_var','dx_var']}
X = {5:'age_expansion',22:'reentry',63:'decay_cov'}
T = {5:'age_mid',22:'reentry_reverse',63:'decay_reverse'}
OK = {k:f'spell{k}_ready' for k in W}
COLUMNS = list(dict.fromkeys(c for k in W for c in W[k]+[X[k],T[k],OK[k]]))


def moments(a,b):
    if len(a)!=len(b) or len(a)<3 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('transition sample')
    x = a-a.mean() if np.ptp(a) else np.zeros(len(a))
    y = b-b.mean() if np.ptp(b) else np.zeros(len(b))
    return np.mean(x*x),np.mean(y*y),np.mean(x*y),np.mean(x[::-1]*y)


def personal(event,m,p,x):
    """The first run and a run immediately after a broken date are censored."""
    n = len(event)
    out = {c:np.zeros(n) for c in COLUMNS}
    start = None
    for u in range(n):
        if event[u]!=1.:
            start = None
        elif u and event[u-1]==0.:
            start = u
        if start is not None and np.isfinite(m[start:u+1]).all():
            a = u-start+1
            g = slice(start,u+1)
            age = np.log1p(a)
            for c,v in zip(SHARED,[age,m[start],m[u],m[g].mean(),p[g].mean(),x[g].mean()]):
                out[c][u] = v
            out[X[5]][u] = age*(m[u]-m[start])
            out[T[5]][u] = age*(m[u]+m[start])/2.
            out[OK[5]][u] = 1.
            if a>=4:
                dx = np.diff(x[g])
                va,vb,cov,back = moments(m[start:u],dx)
                out['dx_mean'][u] = dx.mean()
                out['m_inside_var'][u],out['dx_var'][u] = va,vb
                out[X[63]][u],out[T[63]][u],out[OK[63]][u] = cov,back,1.
        if u<22:
            continue
        idx = slice(u-22,u+1)
        if not (np.isfinite(event[idx]).all() and np.isfinite(m[idx]).all()):
            continue
        origin = u-22+np.flatnonzero(event[u-22:u]==0.)
        b = len(origin)
        if b<3:
            continue
        left,right = m[origin],event[origin+1]
        va,_,cov,back = moments(left,right)
        for c,v in zip(W[22],[b/22.,left.mean(),right.mean(),va,m[u],p[origin].mean()]):
            out[c][u] = v
        out[X[22]][u],out[T[22]][u],out[OK[22]][u] = cov,back,1.
    return np.column_stack([out[c] for c in COLUMNS])


def features(raw):
    if (not raw.index.equals(pd.RangeIndex(len(raw))) or raw.duplicated(KEY).any()
            or raw[KEY].isna().any().any() or not raw.date.dt.normalize().equals(raw.date)
            or not np.isfinite(raw[['rv','jump']]).all(axis=None)
            or not raw.jump.between(0.,raw.rv).all()):
        raise ValueError('inputs')
    broken = raw.ticker.eq('IRAO')&raw.date.eq(BREAK)
    event = raw.jump.gt(0.).astype(float).mask(broken)
    # Subtract integer counts before division so that own activity has no effect.
    bydate = event.groupby(raw.date)
    count = bydate.transform('count')-event.notna().astype(int)
    other = bydate.transform('sum')-event.fillna(0.)
    m = other.div(count.where(count.ge(2)))
    x = raw.jump.div(raw.rv.where(raw.rv.gt(0.),1.))
    out = np.zeros((len(raw),len(COLUMNS)))
    for _,g in raw.groupby('ticker'):
        if not g.date.is_monotonic_increasing:
            raise ValueError('order')
        out[g.index] = personal(*(a.loc[g.index].to_numpy() for a in (event,m,count/16.,x)))
    if not np.isfinite(out).all():
        raise ValueError('nonfinite state')
    return pd.DataFrame(out,index=raw.index,columns=COLUMNS)
