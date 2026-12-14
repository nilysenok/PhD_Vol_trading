"""Only saved C119 dates, events, witnesses and order links."""
from fractions import Fraction
import json
import numpy as np
import pandas as pd
from c113_saved_policy import fill_links
from c110_spec import deadline


def require(ok,label):
    if not ok:
        raise ValueError('C119 saved '+label)


def recover(x):
    up,down,first = [],[],-1
    for i in sorted(x):
        if i-1 not in x or x[i].volume<=0 or x[i-1].volume<=0:
            continue
        before,r = x[i-1].close,x[i]
        if before>r.open and r.close>=before:
            up.append(r.bar)
        if before<r.open and r.close<=before:
            down.append(r.bar)
        if len(up)>=max(3,len(down)+1) and first<0:
            first = r.bar
    return dict(R=up,G=down,first=first),first!=-1 and len(up)>len(down),''


def vote(ticker,y):
    if ticker not in y:
        return {},False,'incomplete'
    j = sorted(k for k in y if k!=ticker)
    def rank(i):
        return sum(Fraction(y[k][i].close)*Fraction(y[ticker][65].close) <
                   Fraction(y[ticker][i].close)*Fraction(y[k][65].close) for k in j)
    a,b = rank(77),rank(106)
    return dict(J=j,a=a,b=b,mid=y[ticker][77].bar),a<=len(j)//4 and b>len(j)//2,'support' if len(j)<8 else ''


def pair(x,level):
    spans = []
    data = dict(L=float(level).hex(),pairs=spans)
    pos = 66
    while pos<=106 and len(spans)<2:
        if pos not in x or x[pos].volume<=0:
            return data,False,'broken'
        if x[pos-1].close>=level>x[pos].close:
            start = pos
            while x[pos].close<level:
                pos += 1
                if pos>106:
                    return data,False,''
                if pos not in x or x[pos].volume<=0:
                    return data,False,'broken'
            items = [x[k] for k in range(start,pos+1)]
            low = min(r.close for r in items)
            volume = sum(Fraction(float(r.volume)) for r in items)
            spans.append([x[start].bar,x[pos].bar,float(low).hex(),str(volume),pos-start])
        pos += 1
    if len(spans)!=2:
        return data,False,''
    a,b = spans
    return data,(float.fromhex(a[2])<float.fromhex(b[2]) and Fraction(a[3])>Fraction(b[3]) and b[4]<=a[4]),''


def decision(name,ticker,x,peers,common):
    if 65 not in x or 106 not in x:
        return 'missing','',None
    p,z = x[65],x[106]
    if p.volume<=0 or z.volume<=0:
        return 'zero','',None
    if not (p.source_ready and z.source_ready and common.A20>0 and common.Q0>0):
        return 'cold','',None
    a,b = (p.R3,z.R3) if name[5:7]=='S5' else (p.Wstd+.6*p.A14,z.Wstd+.6*z.A14)
    guard = z.close>b if name[5:7]=='S5' else z.close>=b
    if name[-1]=='1':
        d,ok,reason = recover(x)
    elif name[-1]=='2':
        d,ok,reason = vote(ticker,peers)
    else:
        d,ok,reason = pair(x,a)
        guard = guard and z.close>=a
    if not reason:
        reason = 'rejected' if not ok else 'guard' if not guard else 'accepted'
    return reason,json.dumps(d,sort_keys=True,separators=(',',':')) if d else '',b


def slots(frame,native):
    t = native.vremya
    keep = (t==t.dt.round('10min')) & (t.dt.hour*60+t.dt.minute).between(650,1060)
    part = native[keep].copy()
    for key in ('close','open','volume'):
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
    peers,days,events = {},[],[]
    if name[-1]=='2':
        for t,b in raw.items():
            n = native[native.ticker==t]
            for day,x in slots(b,n).items():
                if all(i in x and x[i].volume>0 for i in (65,77,106)):
                    peers.setdefault(day,{})[t]={i:x[i] for i in (65,77,106)}
    for t,b in raw.items():
        n = native[native.ticker==t]
        groups = slots(b,n)
        for day in n.den.drop_duplicates():
            x = groups.get(day,{})
            reason,stats,limit = decision(name,t,x,peers.get(day,{}),common[t,day])
            i = x[106].bar if 106 in x else -1
            days.append((t,day,i,reason,stats,reason=='accepted'))
            if reason=='accepted':
                at = day+pd.Timedelta(minutes=1070)
                sid = f'C119|{strategy}|{t}|{at.isoformat()}|{name}|0'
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
