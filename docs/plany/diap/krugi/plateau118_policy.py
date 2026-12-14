"""Saved C118 crossing, linkage, votes and execution checks."""
import json
from fractions import Fraction
import numpy as np
import pandas as pd
from c113_saved_policy import fill_links
from c110_spec import deadline


def require(ok,label):
    if not ok:
        raise ValueError('C118 saved '+label)



def check_stream(ticker,b,n,strategy,common,expected,q):
    n = n.reset_index(drop=True)
    for key in ('close','high','low','volume'):
        n[key] = b[key].to_numpy()[n.bar]
    d = n.groupby('den').agg({'high':'max','low':'min','close':'last'}).shift()
    if strategy=='S5':
        p = (d.high+d.low+d.close)/3
        lo = n.den.map(d.low-2*(d.high-p))
        hi = n.R3
        down = (n.close<lo)&(n.close.shift()>=lo)
    else:
        hi,lo = n.Wstd+.6*n.A14,n.Wstd-.6*n.A14
        zone = n.close<=lo
        down = zone & (~zone.shift(fill_value=True))
    up = n['cross_'+strategy]
    minutes = n.vremya.dt.hour*60+n.vremya.dt.minute
    use = (minutes>=660)&(minutes<(1070 if strategy=='S5' else 1020))
    groups = {}
    for r in n[use&(up|down)&(n.vremya==n.vremya.dt.round('10min'))].itertuples():
        for sign in ([1,-1] if up.iat[r.Index] and down.iat[r.Index] else [1 if up.iat[r.Index] else -1]):
            level = float((lo if sign<0 else hi).iat[r.Index])
            a,volume = common[ticker,r.den]
            ready = bool(r.source_ready and a>0 and volume>0)
            ok = r.volume>0 and r.volume>=((2 if strategy=='S5' else 3)+q*.5)*r.Vbar20
            typical = (r.high+r.low+r.close)/3
            expected.append((ticker,r.bar,sign,level,typical,float(r.volume),ready,ok,ok and ready))
            if ready and ok:
                groups.setdefault(r.den,[]).append(expected[-1])
    return groups,n[n.vremya==n.den+pd.Timedelta(minutes=1060)].set_index('den').bar.to_dict()


def votes(points,close,m):
    scores = [Fraction() for _ in range(3)]
    def direction(x,y):
        return int(x>y)-int(x<y)
    z = [p[4] for p in points[1:]]+[close]
    for p,last in zip(points,z):
        w = Fraction(p[5])
        scores[0] += w*p[2]
        scores[1] += w*direction(close,p[3])
        scores[2] += w*direction(last,p[4])
    witness = dict(A=str(scores[0]),B=str(scores[1]),F=str(scores[2]),
                   bars=[int(p[1]) for p in points],z=[float(x).hex() for x in z])
    return json.dumps(witness,separators=(',',':'),sort_keys=True),scores[m-1]>0


def audit_votes(tables,raw,name,q):
    from c116_saved_policy import windows
    strategy = name[5:7]
    windows(tables,raw,strategy)
    common = {(r.ticker,r.den):(r.A20,r.Q0) for r in tables['source_common'].itertuples()}
    crosses,days,events = [],[],[]
    for ticker,b in raw.items():
        native = tables['source_native']
        n = native[native.ticker==ticker]
        groups,slots = check_stream(ticker,b,n,strategy,common,crosses,q)
        for day in n.den.drop_duplicates():
            i = slots.get(day,-1)
            points = groups.get(day)
            stats,ok = '',False
            if i<0:
                why = 'missing'
            elif b.volume.iat[i]==0:
                why = 'zero'
            elif not points:
                why = 'none'
            else:
                stats,ok = votes(points,b.close.iat[i],int(name[-1]))
                why = 'accepted' if ok else 'rejected'
            days.append((ticker,day,i,why,stats,ok))
            if ok:
                t = day+pd.Timedelta(minutes=1070)
                sid = f'C118|{strategy}|{ticker}|{t.isoformat()}|{name}|{q}'
                events.append((ticker,sid,strategy,i,b.vremya.iat[i],t,day,True,
                               common[ticker,day][1],points[-1][3],'ready'))
    for key,rows in [('crossings',crosses),('evening',days),('events',events)]:
        frame = tables[key]
        require(list(frame.itertuples(index=False,name=None))==rows,key)
        for field in ('ready','volume_ok','qualified','admitted','admission_ready'):
            if field in frame and len(frame):
                require(frame[field].dtype.kind=='b',field)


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


def verify_policy(tables,meta,raw,name,q):
    require(meta['policy_id']==name and type(meta['offset'])==int and meta['offset']==q and q in (-1,1),'metadata')
    audit_votes(tables,raw,name,q)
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
