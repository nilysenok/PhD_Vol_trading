"""K562. Measured sign of local excess, run surprise and replacement among peers."""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import bv558 as audit, krug549_551 as mem
from .krug513_515 import KEY, BREAK

BASE = ['log_scale','relative_day','on','fraction','count5','count22']
EXTRA = {5:['residual_neg559','residual_first559'],22:['crossings'],
         63:['donors','thin','before','after','interaction','turn']}
X = {5:'impulse',22:'duration',63:'entry'}
FIELDS = BASE+[s for group in EXTRA.values() for s in group]+list(X.values())+['length']
FEATURES = ['B',*mem.mix.edge.COMMON[:3],*FIELDS]


def signs(bars,raw):
    times = bars.timestamp
    if not times.is_monotonic_increasing or times.duplicated().any() or times.isna().any():
        raise ValueError('bar order')
    prices = bars.close.to_numpy()
    if not (np.isfinite(prices)&(prices>0)).all() or len(prices)<2:
        raise ValueError('prices')
    r = np.log(prices[1:]/prices[:-1])
    dates = times.dt.normalize().to_numpy()[1:]
    start = np.r_[True,dates[1:]!=dates[:-1]]
    if not np.array_equal(dates[start],raw.date.to_numpy()):
        raise ValueError('bar dates')
    pair = np.abs(r[1:]*r[:-1])
    pair[start[1:]] = 0.
    local = r*r-(np.pi/4.)*(np.r_[0.,pair]+np.r_[pair,0.])
    def total(a):
        return np.add.reduceat(a,np.flatnonzero(start))
    rv,bv,jump = raw.rv.to_numpy(),raw.bv.to_numpy(),raw.jump.to_numpy()
    np.testing.assert_allclose(total(r*r),rv,atol=1.e-14,rtol=1.e-10)
    np.testing.assert_allclose(total(local),rv-bv,atol=1.e-14,rtol=1.e-10)
    positive = np.maximum(0.,local)
    denom = total(positive)
    sign = -np.sign(r)
    direction = total(sign*positive)/np.where(denom>0.,denom,1.)
    y = np.where(rv>0.,rv,1.)
    return np.column_stack((total(sign*r*r)/y,(sign*r*r)[start]/y,direction*jump/y))


def spell(bits):
    if bits.ndim!=2 or not (np.isin(bits,[0,1])).all():
        raise ValueError('binary window')
    n = bits.shape[1]
    matches = bits[:,::-1]==bits[:,[-1]]
    k = matches.sum(axis=1)
    length = matches.cumprod(axis=1).sum(axis=1)
    sign = 2.*bits[:,-1]-1.
    expected = n/(n+1-k)
    return length,sign*length/n,sign*(length-expected)/n


def peers(events):
    if events.ndim!=2 or events.shape[1]!=16:
        raise ValueError('peer panel')
    a,b = events[:-1],events[1:]
    ok = np.isfinite(a)&np.isfinite(b)
    m = ok.sum(axis=1)
    def mean(x):
        return np.where(m>=2,np.where(ok,x,0.).sum(axis=1)/np.maximum(m,1),0.)
    u,v = mean(a),mean(b)
    entrant = np.where(ok,(1.-a)*b,0.).sum(axis=1)
    old = np.where(ok,a,0.).sum(axis=1)
    current = np.where(ok,b,0.).sum(axis=1)
    turn = np.where(m>=2,(entrant*m-(m-old)*current)/np.maximum(m,1)**2,0.)
    return np.column_stack((m/16.,m<2,u,v,u*v,turn))


def features(frame,direction):
    if frame.duplicated(KEY).any() or not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError('dates')
    broken = frame.ticker.eq('IRAO')&frame.date.eq(BREAK)
    event = frame.jump.gt(0.).astype(float).mask(broken)
    grid = frame[KEY].assign(on=event).pivot(index='date',columns='ticker',values='on')
    values = pd.DataFrame(index=frame.index,columns=FIELDS,dtype=float)
    for name,g in frame.groupby('ticker'):
        if len(g)<=22:
            continue
        if not g.date.is_monotonic_increasing:
            raise ValueError('order')
        dates = g.date.to_numpy()
        groups = grid.drop(columns=name).reindex(dates).to_numpy()
        info = peers(groups)
        seq = np.lib.stride_tricks.sliding_window_view(event.loc[g.index].to_numpy()[:-1],22)
        use = g.B.notna().to_numpy()[22:]
        if not use.any():
            continue
        ix = g.index[22:][use]
        prev = g.index[21:-1][use]
        history = seq[use]
        _,length,x = spell(history)
        on = history[:,-1]
        prior = frame.rv.loc[prev].to_numpy()
        scale = g.B.loc[ix].to_numpy()
        fraction = frame.jump.loc[prev].to_numpy()/prior
        values.loc[ix,BASE] = np.column_stack((np.log(scale),np.log(prior/scale),on,
            fraction,history[:,-5:].mean(axis=1),history.mean(axis=1)))
        values.loc[ix,EXTRA[5]+[X[5]]] = direction[prev]
        values.loc[ix,['crossings','length',X[22]]] = np.column_stack((
            np.count_nonzero(np.diff(history,axis=1),axis=1),length,x))
        # The last pair in info is for the last two personal dates.
        # Row for query j uses pair e=j-2, d=j-1, hence position j-2.
        other = info[20:-1][use]
        values.loc[ix,EXTRA[63]] = other
        values.loc[ix,X[63]] = (1.-on)*other[:,-1]
    if not np.isfinite(values[frame.B.notna()].to_numpy()).all():
        raise ValueError('query features')
    return values


@lru_cache(None)
def prepare(end):
    raw = audit.matrix(end)
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    direction = np.empty((len(raw),3))
    for t,g in raw.groupby('ticker'):
        bars = audit.read(t,end)
        ref = refs.loc[(end,t)]
        if ref.source_sha!=audit.digest(g) or ref.sha256!=audit.digest(bars):
            raise ValueError('A558 changed')
        direction[g.index] = signs(bars,g)
    x,z,_ = mem.prepare(end)
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    daily = features(raw.assign(B=x.B),direction)
    x = x.join(daily,validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    target = raw[KEY+['rv','jump']].rename(columns={'date':'tp','rv':'observed'})
    z = z.merge(target,on=['ticker','tp'],how='left',validate='many_to_one')
    if not z.observed.eq(z.y).all():
        raise ValueError('Y')
    return x,z,None
