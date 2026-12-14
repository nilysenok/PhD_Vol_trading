"""C114 exact-time peer electorate. All row numbers refer to saved raw positions."""
import numpy as np
import pandas as pd

TRIPLES = 'ticker bar i0 i1 a b complete peers n sa sb ready level hit first'.split()
EVENTS = 'ticker source_id strategy bar signal_start signal_time signal_date admission_ready Q0 L_star reason'.split()
STEP = pd.Timedelta(minutes=10)


def first_damage(frames):
    bad = []
    for ticker, raw in frames.items():
        t = pd.DatetimeIndex(raw.vremya)
        if t.hasnans or t.tz is not None or (np.diff(t.asi8)<STEP.value).any():
            raise ValueError('Dates must be ordered disjoint M10 bars')
        x = raw[['open','high','low','close','volume']].to_numpy(float)
        o,hi,lo,c,v = x.T
        ok = (np.isfinite(x).all(axis=1)&(lo>0)&(v>=0)&
              (hi>=np.maximum(o,c))&(lo<=np.minimum(o,c)))
        for when, mask in ((1,~(np.isfinite(o)&(o>0))), (0,~ok)):
            if mask.any():
                bad.append((t[mask.argmax()]+(1-when)*STEP,when,ticker))
    return min(bad,default=None)


def observations(ctx, strategy, h):
    b = ctx['bars']
    t = pd.DatetimeIndex(b.vremya)
    s = ctx['standard']
    end = 1070 if strategy=='S5' else 1020
    s = s[(s.minute>=660)&(s.minute<end)&(s.vremya.dt.floor('10min')==s.vremya)]
    now = pd.DatetimeIndex(s.vremya)
    i = s.bar.to_numpy('int64')
    delta = pd.Timedelta(minutes=h)
    indices = []
    for stamp in (now-2*delta,now-delta):
        indices.append(np.where(stamp.hour>=10,t.get_indexer(stamp),-1))
    u,w = indices
    c,v = b.close.to_numpy(float),b.volume.to_numpy(float)
    ok = (u>=0)&(w>=0)&(v[u]>0)&(v[w]>0)&(v[i]>0)
    a = np.where(ok,np.sign(c[w]-c[u]),0).astype(int)
    z = np.where(ok,np.sign(c[i]-c[w]),0).astype(int)
    day = ctx['days'].reindex(s.den)
    ready = s.source_ready.to_numpy(bool)&(day.A20.to_numpy()>0)&(day.Q0.to_numpy()>0)
    limit = (s.R3 if strategy=='S5' else s.Wstd+.6*s.A14).to_numpy(float)
    if not np.isfinite(limit[ready]).all():
        raise ValueError('Corrupt defined level')
    level = ready & ((c[i]>limit) if strategy=='S5' else (c[i]>=limit))
    return pd.DataFrame(dict(ticker=ctx['ticker'],bar=i,i0=u,i1=w,a=a,b=z,
        complete=ok,ready=ready,level=level,Q0=day.Q0.to_numpy(),L_star=limit),index=now)


def vote(contexts, name, h):
    strategy = name[5:7]
    parts = []
    for k,ctx in enumerate(contexts.values()):
        x = observations(ctx,strategy,h)
        x['bit'] = x.complete.astype(int)*(1<<k)
        parts.append(x)
    rows = pd.concat(parts)
    totals = rows.groupby(level=0)[['a','b','bit','complete']].transform('sum')
    for key,col in zip(('sa','sb','peers','n'),totals.columns):
        rows[key] = totals[col]-rows[col].astype(int)
    if name[-1]=='1':
        pattern = (rows.a>0)&(rows.sa<=0)&(rows.sb>0)
    elif name[-1]=='2':
        pattern = (rows.a<=0)&(rows.sa>0)&(rows.sb>0)
    else:
        pattern = (rows.a>0)&(rows.sa>0)&(rows.sb<0)
    rows['hit'] = pattern & (rows.b>0)&(rows.n>=8)&rows.complete&rows.level
    rows['first'] = rows.hit & (rows.hit.groupby([rows.ticker,rows.index.normalize()]).cumsum()==1)
    events = rows[rows['first']].copy()
    events['signal_start'] = events.index
    events['signal_date'] = events.index.normalize()
    events['signal_time'] = events.index+STEP
    events['reason'],events['strategy'],events['admission_ready'] = 'ready',strategy,True
    events['source_id'] = [f'C114|{strategy}|{t}|{at.isoformat()}|{name}|{h}'
                           for t,at in zip(events.ticker,events.signal_time)]
    return dict(triples=rows[TRIPLES].reset_index(drop=True), events=events[EVENTS].reset_index(drop=True))
