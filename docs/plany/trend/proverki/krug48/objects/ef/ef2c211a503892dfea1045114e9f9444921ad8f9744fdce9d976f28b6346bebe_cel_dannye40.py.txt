"""Same bounded source/old market, with explicit H1-to-H4 provenance only."""
import numpy as np
import pandas as pd
import hashlib
import cel_dannye as D
import cel_dannye3 as D3

def bit_equal(a,b,label):
    a,b=np.asarray(a),np.asarray(b)
    if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():raise ValueError('time40 base mismatch '+label)

def attach_time40(mk,h):
    if not {'ticker','datetime','open','high','low','close'}<=set(h):raise ValueError('time40 missing source columns')
    if not pd.api.types.is_datetime64_any_dtype(h.datetime):raise ValueError('time40 datetime type missing')
    if h.datetime.dt.tz is not None:raise ValueError('time40 timezone requires explicit contract, no implicit conversion')
    if not h.datetime.dt.hour.between(*D3.HOURS).all():raise ValueError('time40 source outside unchanged10..18 window')
    raw=h[['open','high','low','close']].to_numpy(float)
    valid=np.isfinite(raw).all(axis=1)&(raw[:,1]>=raw[:,2])&(raw[:,0]>=raw[:,2])&(raw[:,0]<=raw[:,1])&(raw[:,3]>=raw[:,2])&(raw[:,3]<=raw[:,1])
    if not valid.all():raise ValueError('time40 malformed source H1 OHLC')
    aggregate=D.to_h4(h)
    clocks={}
    for t,b1 in mk.bars['H1'].items():
        g=h[h.ticker==t].reset_index(drop=True)
        if not len(g) or not g.datetime.is_monotonic_increasing or g.datetime.duplicated().any():raise ValueError('time40 unsorted/ambiguous H1 '+t)
        ts=g.datetime.to_numpy(dtype='datetime64[ns]');days=ts.astype('datetime64[D]')
        if np.isnat(ts).any():raise ValueError('time40 missing datetime '+t)
        bit_equal(days,b1.day,t+' H1 day')
        for col,attr in [('open','o'),('high','h'),('low','l'),('close','c')]:bit_equal(g[col].to_numpy(float),getattr(b1,attr),t+' H1 '+col)
        h4=aggregate[aggregate.ticker==t].reset_index(drop=True);b4=mk.bars['H4'][t]
        bit_equal(h4.datetime.to_numpy(dtype='datetime64[D]'),b4.day,t+' H4 day')
        for col,attr in [('open','o'),('high','h'),('low','l'),('close','c')]:bit_equal(h4[col].to_numpy(float),getattr(b4,attr),t+' H4 '+col)
        group=g.groupby(g.datetime.dt.normalize(),sort=False).cumcount().to_numpy()//4
        membership=[np.flatnonzero((days==d)&(group==k)) for d,k in zip(h4.datetime.to_numpy(dtype='datetime64[D]'),h4.groupby(h4.datetime.dt.normalize(),sort=False).cumcount())]
        if len(membership)!=len(b4.c) or any(not len(ix) for ix in membership):raise ValueError('time40 membership lost '+t)
        flat=np.concatenate(membership)
        if not np.array_equal(flat,np.arange(len(g))):raise ValueError('time40 incomplete/overlapping H1 membership '+t)
        for j,ix in enumerate(membership):
            if (days[ix]!=b4.day[j]).any() or np.any(np.diff(ts[ix])<=np.timedelta64(0,'ns')):raise ValueError('time40 bad H4 member order '+t)
        clocks[t]={'h1_ts':ts,'h1_day':days,'h4_members':tuple(membership),
                   'source_ts_sha256':hashlib.sha256(ts.tobytes()).hexdigest(),
                   'signal_first_ts':ts[np.array([ix[0] for ix in membership])],
                   'signal_last_ts':ts[np.array([ix[-1] for ix in membership])],
                   'proof':'first observed H1 open <= first included H1 <= last included H1; decision after completed group; no measured exact close'}
    if set(mk.bars['H4'])!=set(clocks):raise ValueError('time40 tickers incomplete')
    mk.ref={**(mk.ref or {}),'time40':clocks}
    return mk

def load_market40(mode='razrabotka',hourly=D.HOURLY,imoex=D.IMOEX,rate=D.RATE_MACRO):
    last=D.last_day(mode)  # enum + gate authorization before any input read
    h=D3.read_hourly(mode,hourly);idx=D.read_imoex(mode,imoex);r=D.read_rate(mode,rate)
    mk=D3.build_market3(h,idx,mode,last,r)
    return attach_time40(mk,h)

def market40():
    mk=load_market40()
    rate=D.read_rate('razrabotka')
    return mk,rate
