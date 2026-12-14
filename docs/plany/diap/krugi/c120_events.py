"""High-volume anchor events at 17:50. No search after an anchor is fixed."""
import json
from fractions import Fraction
import pandas as pd
from c114_votes import EVENTS

EVENING = 'ticker day end_bar reason stats admitted'.split()


def priority(r):
    return -float(r.volume),r.bar


def highs(slots,bars,offset):
    if any(s not in slots or slots[s].volume<=0 for s in (1040,1050)):
        return {},False,'incomplete'
    k = 3+offset
    chosen = sorted([r for r in bars if r.minute<=950],key=priority)[:k]
    limit = max((float(r.high) for r in chosen),default=None)
    d = dict(bars=[r.bar for r in chosen],H='' if limit is None else limit.hex())
    if len(chosen)<k:
        return d,False,'support'
    return d,all(slots[s].close>limit for s in (1040,1050,1060)),''


def flow(bars,offset):
    falling = [r for r in bars if r.minute<=950 and r.close<r.open]
    if not falling:
        return dict(bar=-1,U='0',D='0',T='0'),False,'support'
    pivot = min(falling,key=priority)
    up = down = total = Fraction()
    for r in bars:
        if r.bar<=pivot.bar:
            continue
        v = Fraction(float(r.volume))
        total += v
        if r.low>pivot.high:
            up += v
        elif r.high<pivot.low:
            down += v
    d = dict(bar=pivot.bar,U=str(up),D=str(down),T=str(total))
    return d,total>0 and 12*(up-down)>(4+offset)*total,''


def rising(bars,offset):
    groups = ((650,770),(780,900),(910,1050))
    pick = [min((r for r in bars if start<=r.minute<=end and r.open<r.close),
                key=priority,default=None) for start,end in groups]
    v = [Fraction(float(r.volume)) if r else Fraction() for r in pick]
    d = dict(bars=[r.bar if r else -1 for r in pick],volumes=list(map(str,v)))
    if None in pick:
        return d,False,'support'
    a,b,c = pick
    return d,(a.low<b.low<c.low and bars[-1].close>c.high and
              8*v[2]>=(4+offset)*(v[0]+v[1])),''


def outcome(slots,day,name,offset):
    a,z = slots.get(650),slots.get(1060)
    if a is None or z is None:
        return 'missing','',None
    if min(a.volume,z.volume)<=0:
        return 'zero','',None
    if not (a.source_ready and z.source_ready and day.A20>0 and day.Q0>0):
        return 'cold','',None
    limit = z.R3 if name[5:7]=='S5' else z.Wstd+.6*z.A14
    guard = z.close>limit if name[5:7]=='S5' else z.close>=limit
    bars = [r for r in slots.values() if r.volume>0]
    if name[-1]=='1':
        stats,ok,why = highs(slots,bars,offset)
    elif name[-1]=='2':
        stats,ok,why = flow(bars,offset)
    else:
        stats,ok,why = rising(bars,offset)
    reason = why or ('rejected' if not ok else 'accepted' if guard else 'guard')
    return reason,json.dumps(stats,sort_keys=True,separators=(',',':')) if stats else '',limit


def evaluate(contexts,name,offset,damage):
    strategy = name[5:7]
    rows,events = [],[]
    for ticker,ctx in sorted(contexts.items()):
        b = ctx['standard']
        use = b.minute.between(650,1060)&(b.vremya==b.vremya.dt.floor('10min'))
        columns = 'bar den minute volume open close low high R3 Wstd A14 source_ready vremya'.split()
        groups = {}
        for r in b.loc[use,columns].itertuples():
            groups.setdefault(r.den,{})[r.minute]=r
        for day in ctx['source_days'].index:
            at = day+pd.Timedelta(minutes=1070)
            if damage and (at>damage[0] or (at==damage[0] and not damage[1])):
                continue
            slots = groups.get(day,{})
            common = ctx['days'].loc[day]
            why,stats,limit = outcome(slots,common,name,offset)
            end = slots.get(1060)
            rows.append((ticker,day,-1 if end is None else end.bar,why,stats,why=='accepted'))
            if why=='accepted':
                sid = f'C120|{strategy}|{ticker}|{at.isoformat()}|{name}|{offset}'
                events.append((ticker,sid,strategy,end.bar,end.vremya,at,day,True,common.Q0,limit,'ready'))
    return dict(evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENTS))
