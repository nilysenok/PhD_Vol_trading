"""Only saved C120 dates, events, witnesses and order links."""
from fractions import Fraction
import json
import numpy as np
import pandas as pd
from c113_saved_policy import fill_links
from c110_spec import deadline


def require(ok,label):
    if not ok:
        raise ValueError('C120 saved '+label)


def pick(rows):
    return max(rows,key=lambda r:(float(r.volume),-r.bar),default=None)


def claims(name,x):
    good = {i:r for i,r in x.items() if r.volume>0}
    early = [r for i,r in good.items() if i<=95]
    if name[-1]=='1':
        if 104 not in good or 105 not in good:
            return {},False,'incomplete'
        top = []
        while len(top)<3 and early:
            r = pick(early)
            early.remove(r)
            top.append(r)
        h = max((float(r.high) for r in top),default=0.)
        d = dict(bars=[r.bar for r in top],H=h.hex() if top else '')
        return d,min(x[i].close for i in (104,105,106))>h,'support' if len(top)<3 else ''
    if name[-1]=='2':
        p = pick(r for r in early if r.open>r.close)
        if p is None:
            return dict(bar=-1,U='0',D='0',T='0'),False,'support'
        after = [r for r in good.values() if r.bar>p.bar]
        def weight(group):
            return sum(Fraction.from_float(float(r.volume)) for r in group)
        u = weight(r for r in after if r.low>p.high)
        d = weight(r for r in after if r.high<p.low)
        t = weight(after)
        return dict(bar=p.bar,U=str(u),D=str(d),T=str(t)),t>0 and 3*(u-d)>t,''
    parts = [range(65,78),range(78,91),range(91,106)]
    chosen = [pick(good[i] for i in part if i in good and good[i].close>good[i].open) for part in parts]
    v = [Fraction(float(r.volume)) if r else 0 for r in chosen]
    d = dict(bars=[r.bar if r else -1 for r in chosen],volumes=[str(n) for n in v])
    if not all(chosen):
        return d,False,'support'
    a,b,c = chosen
    return d,a.low<b.low<c.low and x[106].close>c.high and 2*v[-1]>=sum(v[:2]),''


def decision(name,x,common):
    if 65 not in x or 106 not in x:
        return 'missing','',None
    p,z = x[65],x[106]
    if p.volume<=0 or z.volume<=0:
        return 'zero','',None
    if not (p.source_ready and z.source_ready and common.A20>0 and common.Q0>0):
        return 'cold','',None
    b = z.R3 if name[5:7]=='S5' else z.Wstd+.6*z.A14
    guard = z.close>b if name[5:7]=='S5' else z.close>=b
    d,ok,reason = claims(name,x)
    if not reason:
        reason = 'rejected' if not ok else 'guard' if not guard else 'accepted'
    return reason,json.dumps(d,sort_keys=True,separators=(',',':')) if d else '',b


def slots(frame,native):
    t = native.vremya
    keep = (t==t.dt.round('10min')) & (t.dt.hour*60+t.dt.minute).between(650,1060)
    part = native[keep].copy()
    for key in ('close','open','volume','high','low'):
        part[key] = frame[key].to_numpy()[part.bar]
    result = {}
    for r in part.itertuples():
        r = r._replace(bar=int(r.bar),close=float(r.close))
        result.setdefault(r.den,{})[r.vremya.hour*6+r.vremya.minute//10] = r
    return result


def audit_votes(tables,raw,name):
    from c116_saved_policy import windows
    strategy = name[5:7]
    windows(tables,raw,strategy)
    native = tables['source_native']
    common = {(r.ticker,r.den):r for r in tables['source_common'].itertuples()}
    days,events = [],[]
    for t,b in raw.items():
        n = native[native.ticker==t]
        groups = slots(b,n)
        for day in n.den.drop_duplicates():
            x = groups.get(day,{})
            reason,stats,limit = decision(name,x,common[t,day])
            i = x[106].bar if 106 in x else -1
            days.append((t,day,i,reason,stats,reason=='accepted'))
            if reason=='accepted':
                at = day+pd.Timedelta(minutes=1070)
                sid = f'C120|{strategy}|{t}|{at.isoformat()}|{name}|0'
                events.append((t,sid,strategy,i,b.vremya.iat[i],at,day,True,common[t,day].Q0,limit,'ready'))
    for key,rows in [('evening',days),('events',events)]:
        frame = tables[key]
        require(list(frame.itertuples(index=False,name=None))==rows,key)
        if len(frame):
            require(frame['admitted' if key=='evening' else 'admission_ready'].dtype.kind=='b',key)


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
    require(meta['policy_id']==name and type(meta['offset'])==int and meta['offset']==0,'metadata')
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
