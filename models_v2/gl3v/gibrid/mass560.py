"""K563 features only: completed block coupling and local BV-excess mass."""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import bv558 as audit, krug549_551 as mem
from .krug513_515 import KEY, BREAK

BASE = ['log_scale','relative_day','on','fraction','count5','count22']
EXTRA = {5:['nonempty_blocks','block_frequency','block_severity'],
         22:['first_share','quadratic_concentration'],63:[]}
X = {5:'coupling',22:'mass'}
FIELDS = BASE+[s for group in EXTRA.values() for s in group]+list(X.values())
FEATURES = ['B',*mem.mix.edge.COMMON[:3],*FIELDS]


def blocks(bits,fractions):
    """Four chronological five-session blocks; return W5 additions and X5."""
    bits,fractions=np.asarray(bits,float),np.asarray(fractions,float)
    if (bits.ndim!=2 or bits.shape[1]!=20 or fractions.shape!=bits.shape
            or not np.isin(bits,[0.,1.]).all() or not np.isfinite(fractions).all()
            or (fractions<0).any() or (fractions>1).any()):
        raise ValueError('block inputs')
    hits=bits.reshape(-1,4,5).sum(axis=2)
    total=fractions.reshape(-1,4,5).sum(axis=2)
    nonempty=hits>0.;m=nonempty.sum(axis=1)
    frequency=hits/5.
    severity=np.divide(total,hits,out=np.zeros_like(total),where=nonempty)
    denominator=np.maximum(m,1)
    mean_f=(frequency*nonempty).sum(axis=1)/denominator
    mean_a=(severity*nonempty).sum(axis=1)/denominator
    joint=(frequency*severity*nonempty).sum(axis=1)/denominator
    covariance=np.where(m>=2,joint-mean_f*mean_a,0.)
    return np.column_stack((m/4.,mean_f,mean_a,covariance))


def masses(bars,raw):
    """All A558 returns, with both local neighbours confined to their date."""
    times=bars.timestamp
    if (len(times)<2 or times.isna().any() or not times.is_monotonic_increasing
            or times.duplicated().any()):
        raise ValueError('bar order')
    prices=bars.close.to_numpy(float)
    if not (np.isfinite(prices)&(prices>0.)).all():
        raise ValueError('prices')
    r=np.log(prices[1:]/prices[:-1]);dates=times.dt.normalize().to_numpy()[1:]
    start=np.r_[True,dates[1:]!=dates[:-1]]
    if not np.array_equal(dates[start],raw.date.to_numpy()):
        raise ValueError('bar dates')
    ends=np.r_[np.flatnonzero(start)[1:],len(r)]
    result=np.zeros((len(raw),3))
    for i,(lo,hi) in enumerate(zip(np.flatnonzero(start),ends)):
        day=r[lo:hi];q=day*day;absolute=np.abs(day)
        rv=float(raw.rv.iloc[i]);jump=float(raw.jump.iloc[i])
        if not (np.isfinite(rv) and np.isfinite(jump) and 0.<=jump<=rv):
            raise ValueError('daily values')
        np.testing.assert_allclose(q.sum(),rv,atol=1.e-14,rtol=1.e-10)
        previous=np.r_[0.,absolute[:-1]];following=np.r_[absolute[1:],0.]
        excess=np.maximum(0.,q-(np.pi/4.)*absolute*(previous+following))
        if rv>0.:
            shares=q/rv
            result[i,0]=shares[0]
            result[i,1]=np.sum(shares*shares)
            total=excess.sum()
            if jump>0. and total>0.:
                weights=excess/total
                result[i,2]=np.sum(weights*weights)
    if not np.isfinite(result).all():
        raise ValueError('mass features')
    return result


def features(frame,shape):
    if (frame.duplicated(KEY).any() or not frame.index.equals(pd.RangeIndex(len(frame)))
            or np.asarray(shape).shape!=(len(frame),3)):
        raise ValueError('feature keys or shape')
    if not (np.isfinite(frame[['rv','jump']]).all().all()
            and frame.rv.ge(0.).all() and frame.jump.between(0.,frame.rv).all()):
        raise ValueError('daily measurements')
    broken=frame.ticker.eq('IRAO')&frame.date.eq(BREAK)
    event=frame.jump.gt(0.).astype(float).mask(broken)
    fraction=np.divide(frame.jump.to_numpy(),frame.rv.to_numpy(),
                       out=np.zeros(len(frame)),where=frame.rv.to_numpy()>0.)
    values=pd.DataFrame(index=frame.index,columns=FIELDS,dtype=float)
    for _,g in frame.groupby('ticker'):
        if not g.date.is_monotonic_increasing:
            raise ValueError('personal order')
        if len(g)<=22:
            continue
        history=np.lib.stride_tricks.sliding_window_view(event.loc[g.index].to_numpy()[:-1],22)
        use=g.B.notna().to_numpy()[22:]
        if not use.any():
            continue
        if not np.isfinite(history[use]).all():
            raise ValueError('broken history despite available B')
        ix=g.index[22:][use];prev=g.index[21:-1][use]
        scale=frame.B.loc[ix].to_numpy();prior=frame.rv.loc[prev].to_numpy()
        if not ((scale>0.).all() and np.isfinite(scale).all() and (prior>0.).all()):
            raise ValueError('scale or previous day')
        h=history[use]
        values.loc[ix,BASE]=np.column_stack((np.log(scale),np.log(prior/scale),h[:,-1],
            fraction[prev],h[:,-5:].mean(axis=1),h.mean(axis=1)))
        f=np.lib.stride_tricks.sliding_window_view(fraction[g.index][:-1],22)[use]
        values.loc[ix,EXTRA[5]+[X[5]]]=blocks(h[:,-20:],f[:,-20:])
        values.loc[ix,EXTRA[22]+[X[22]]]=np.asarray(shape)[prev]
    if not np.isfinite(values[frame.B.notna()].to_numpy()).all():
        raise ValueError('query features')
    return values


@lru_cache(None)
def prepare(end):
    if end not in audit.ENDS:
        raise ValueError('unregistered prefix')
    raw=audit.matrix(end)
    refs=pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    shape=np.empty((len(raw),3))
    for ticker,g in raw.groupby('ticker'):
        bars=audit.read(ticker,end)
        ref=refs.loc[(end,ticker)]
        if ref.source_sha!=audit.digest(g) or ref.sha256!=audit.digest(bars):
            raise ValueError('A558 changed')
        shape[g.index]=masses(bars,g)
    x,z,_=mem.prepare(end)
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    daily=features(raw.assign(B=x.B),shape)
    x=x.join(daily,validate='one_to_one')
    z=z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    target=raw[KEY+['rv','jump']].rename(columns={'date':'tp','rv':'observed'})
    z=z.merge(target,on=['ticker','tp'],how='left',validate='many_to_one')
    if not z.observed.eq(z.y).all():
        raise ValueError('Y')
    return x,z,None
