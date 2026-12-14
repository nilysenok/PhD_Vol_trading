"""Verify saved activity, daily quotas and actual late fills without strategy calls."""
from fractions import Fraction
import numpy as np
import pandas as pd
from c113_saved_policy import fill_links
from c110_spec import deadline


def require(ok,label):
    if not ok:
        raise ValueError('C116 saved '+label)


def ratios(raw,times):
    result = {t:{} for t in times}
    for ticker,frame in raw.items():
        v = frame.volume.to_numpy(float)
        grid = pd.DatetimeIndex(frame.vremya)
        for t,i in zip(times,grid.get_indexer(times)):
            if i<4 or v[i]<=0 or grid[i-4]!=t-pd.Timedelta(minutes=40):
                continue
            if min(v[i-4:i])>0:
                prior = sum(map(Fraction.from_float,map(float,v[i-4:i])))
                result[t][ticker] = 4*Fraction.from_float(float(v[i]))/prior
    return result


def windows(tables,raw,strategy):
    native = tables['source_native']
    time = native.vremya
    minute = time.dt.hour*60+time.dt.minute
    complete = (time==time.dt.round('10min')) & (minute>=660) & (minute<(1070 if strategy=='S5' else 1020))
    stream = native.loc[complete & native['cross_'+strategy]]
    for frame in raw.values():
        require(((frame.high>=frame.open)&(frame.high>=frame.close)&(frame.low<=frame.open)&
                 (frame.low<=frame.close)&(frame.low>0)&(frame.volume>=0)).all() and
                np.isfinite(frame[['open','high','low','close','volume']]).all().all(),'OHLCV')
        require((np.diff(pd.DatetimeIndex(frame.vremya).asi8)>=600000000000).all(),'overlap')
    return stream


def validate_ballot(r,frame,common,rank,values,mechanism,used,witness):
    other = {t:v for t,v in values.items() if t!=r.ticker}
    x = values.get(r.ticker)
    smaller = [t for t,v in other.items() if x is not None and v<x]
    larger = [t for t,v in other.items() if v>1]
    n,a,b = map(len,(other,smaller,larger))
    masks = tuple(sum(rank[t] for t in group) for group in (other,smaller,larger))
    atr,q0 = common[r.ticker,r.den]
    ready = bool(r.source_ready and atr>0 and q0>0)
    floor = bool(frame.volume.iat[r.bar]>=r.Vbar20)
    passes = (4*a>=3*n) if mechanism==1 else (b>n/2 and ((x or 0)>1)==(mechanism==2))
    hit = bool(x is not None and n>=8 and floor and ready and passes)
    first = hit and (r.ticker,r.den) not in used
    require((witness.complete,witness.ready,witness.floor,witness.peers,witness.slower,
        witness.faster,witness.n,witness.a,witness.b,witness.hit,witness.first)==
        (x is not None,ready,floor,*masks,n,a,b,hit,first),'ballot')
    if first:
        used.add((r.ticker,r.den))
    return first,q0


def audit_votes(tables,raw,name):
    strategy = name[5:7]
    stream = windows(tables,raw,strategy)
    votes,events = tables['votes'],tables['events']
    if len(votes):
        for k in ('bar','peers','slower','faster','n','a','b'):
            require(votes[k].dtype.kind in 'iu','integer '+k)
        for k in ('hit','first','complete','floor','ready'):
            require(votes[k].dtype.kind=='b','predicate '+k)
    rows = {(r.ticker,r.bar):r for r in votes.itertuples()}
    saved = {e.source_id:e for e in events.itertuples()}
    require(len(rows)==len(votes)==len(stream),'all crosses')
    common = {(r.ticker,r.den):(r.A20,r.Q0) for r in tables['source_common'].itertuples()}
    ratios_at = ratios(raw,pd.DatetimeIndex(stream.vremya.unique()))
    rank = {t:1<<j for j,t in enumerate(sorted(raw))}
    used = set()
    for r in stream.itertuples():
        require((r.ticker,r.bar) in rows,'witness not saved')
        first,q0 = validate_ballot(r,raw[r.ticker],common,rank,ratios_at[r.vremya],int(name[-1]),
                                   used,rows[r.ticker,r.bar])
        if first:
            sid = f'C116|{strategy}|{r.ticker}|{r.decision_time.isoformat()}|{name}|4'
            require(sid in saved,'event ID')
            e = saved[sid]
            level = r.R3 if strategy=='S5' else r.Wstd+.6*r.A14
            require((e.ticker,e.bar,e.signal_start,e.signal_time,e.signal_date,e.Q0,e.L_star,e.strategy,
                     e.reason)==(r.ticker,r.bar,r.vremya,r.decision_time,r.den,q0,level,strategy,'ready')
                     and e.admission_ready is True,'event')
    require(len(used)==len(saved)==len(events),'quota')


def link_order(order,e,times,frame,horizon,fills,linked):
    start = e.signal_date+pd.Timedelta(hours=18,minutes=20)
    stop = e.signal_date+pd.Timedelta(hours=19)
    i = times.searchsorted(start)
    missing = i==len(times) or times[i]>=stop
    if missing:
        status = 'pending' if horizon<stop else 'expired'
    else:
        status = 'div' if frame.zapret_div.iat[i] else 'filled'
    require((order.ticker,order.bar,order.status,order.open_bar)==
            (e.ticker,e.bar,status,-1 if missing else i),'evening order')
    if status=='filled':
        cap = deadline(times[i],e.strategy)
        for j,x in ((i,1),(times.searchsorted(cap),0)):
            if j<len(times):
                require(j not in linked and j in fills,'fill missing or repeated')
                row = fills[j]
                require((row.source_id,row.x,row.cap)==(e.source_id,x,cap),'fill ownership')
                linked.add(j)


def verify_policy(tables,meta,raw,name):
    require(meta['policy_id']==name and type(meta['k'])==int and meta['k']==4,'metadata')
    audit_votes(tables,raw,name)
    events,decisions,orders,ledger = (tables[k] for k in ('events','decisions','orders','ledger'))
    reasons = {r.source_id:r for r in decisions.itertuples()}
    intents = {r.source_id:r for r in orders.itertuples()}
    require(len(reasons)==len(decisions)==len(events) and set(ledger.ticker)<=set(raw),'inventory')
    require(len(intents)==len(orders) and decisions.selected.dtype.kind=='b','order ID/type')
    horizon = max(b.vremya.max() for b in raw.values())+pd.Timedelta(minutes=10)
    for t,b in raw.items():
        fills = fill_links(b,ledger[ledger.ticker==t])
        time,linked = pd.DatetimeIndex(b.vremya),set()
        exits = {r.timestamp.normalize():r.bar for r in fills.values() if not r.x}
        for e in events[events.ticker==t].itertuples():
            r = reasons[e.source_id]
            free = b.position.iat[e.bar]==0 and exits.get(e.signal_date,len(time))>e.bar
            why = 'warmup' if e.signal_date.year<2015 else ('selected' if free else 'occupied_or_closed_day')
            require((r.ticker,r.bar,r.decision_time,r.action,r.reason,r.selected)==
                    (t,e.bar,e.signal_time,'source',why,why=='selected'),'decision')
            if r.selected:
                require(e.source_id in intents,'order missing')
                link_order(intents.pop(e.source_id),e,time,b,horizon,fills,linked)
        require(linked==set(fills),'unlinked ledger')
    require(not intents,'foreign order')
