"""C126 admissions at the close of the 17:40 bar, before checking availability."""
import json
from fractions import Fraction
import pandas as pd
from c118_sides import crossings, EVENING, EVENTS, END, STEP
from c126_spec import CENTRES, strategy_for

LIMIT = pd.Timedelta(days=4)
KINDS = ('UP','DOWN','GROUP')


class Tape:
    def __init__(self,n,points,quality):
        self.days = list(n.den.drop_duplicates())
        self.quality = quality
        self.slots = {}
        self.ready = set()
        self.points = {}
        minute = n.vremya.dt.hour*60+n.vremya.dt.minute
        use = minute.isin([1050,1060,1070]) & (n.vremya==n.vremya.dt.floor('10min'))
        for r in n[use].itertuples():
            key = (r.den,(r.vremya.hour*60+r.vremya.minute-1060)//10)
            self.slots[key] = r
            if r.source_ready and r.volume>0 and min(quality[r.den])>0:
                self.ready.add(key)
        days = dict(zip(n.bar,n.den))
        for r in points.itertuples():
            if r.qualified:
                self.points.setdefault(days[r.bar],[]).append(r)
        self.flow = {d:sum((r.direction*Fraction(float(r.weight)) for r in v),Fraction())
                     for d,v in self.points.items()}

    def value(self,day):
        return self.flow.get(day,0)

    def price(self,day,offset=0):
        return float(self.slots[day,offset].close)

    def anchor(self,day,sign):
        rows = [r for r in self.points[day] if r.direction==sign]
        w = [Fraction(float(r.weight)) for r in rows]
        return sum(v*Fraction(float(r.typical)) for v,r in zip(w,rows))/sum(w)


def confirmation(tapes,t,s,u,offset,policy,w):
    group = sorted(i for i,b in tapes.items() if i!=t and (s,0) in b.ready and b.value(s)>0)
    w['group'] = group
    if len(group)<2:
        return 'group'
    if any((u,0) not in tapes[i].ready or (u,offset) not in tapes[i].ready for i in group):
        return 'incomplete'
    w['up'] = [i for i in group if tapes[i].price(u,offset)>tapes[i].price(s)]
    P,U,D = (float.fromhex(w[key]) for key in ('P','U','D'))
    if U>P or D<=U:
        return 'price'
    return 'extra' if policy=='LAG' or 2*len(w['up'])>len(group) else 'breadth'


def condition(tapes,t,policy,seq,offset,w):
    r,p,u,d = seq
    b = tapes[t]
    s = r if policy.startswith('OLD') else p
    price,mid,end = b.price(s),b.price(u,offset),b.price(d)
    value = b.value(s)
    w.update(s=str(s.date()),u=str(u.date()),a=str(value),count=len(b.points.get(s,())),
             P=price.hex(),U=mid.hex(),D=end.hex())
    if policy in ('GROUP','LAG','OLDLAG'):
        if value:
            return 'sign',None
        return confirmation(tapes,t,s,u,offset,policy,w),price
    sign = 1 if policy=='AGE' or policy.endswith('UP') else -1
    if value*sign<=0:
        return 'sign',None
    anchor = b.anchor(s,sign)
    w['anchor'] = str(anchor)
    test = price if policy.startswith('PRICE') else anchor
    ok = policy in ('AGE','SELL') or (end>test and (mid>test)==(sign==1))
    return ('extra' if ok else 'price'),float(anchor)


def classify(tapes,t,index,policy,offset,w):
    b = tapes[t]
    day = b.days[index]
    last = b.slots.get((day,0))
    if last is None:
        return 'missing',None
    if not last.volume:
        return 'zero',None
    a = b.value(day)
    w.update(A=str(a),n=len(b.points.get(day,())))
    if a>0:
        return 'base',float(b.points[day][-1].level)
    if a<0:
        return 'sell',None
    if index<3 or b.days[index-3].year<2015:
        return 'history',None
    seq = b.days[index-3:index+1]
    if any(y-x>LIMIT for x,y in zip(seq,seq[1:])):
        return 'calendar',None
    if any((x,0) not in b.ready for x in seq) or (seq[-2],offset) not in b.ready:
        return 'unready',None
    return condition(tapes,t,policy,seq,offset,w)


def row(tapes,t,index,name,offset):
    b = tapes[t]
    day = b.days[index]
    last = b.slots.get((day,0))
    i = -1 if last is None else int(last.bar)
    policy = KINDS[int(name[-1])-1] if name in CENTRES else name[5:-3]
    w = {}
    reason,level = classify(tapes,t,index,policy,offset,w)
    stats = json.dumps(w,sort_keys=True,separators=(',',':'),allow_nan=False) if w else ''
    ok = reason in ('base','extra')
    event = None
    if ok:
        at = day+END+STEP
        s = strategy_for(name)
        key = f'C126|{s}|{t}|{at.isoformat()}|{name}|{offset}'
        event = (t,key,s,i,day+END,at,day,True,b.quality[day][1],level,'ready')
    return (t,day,i,reason,stats,ok),event


def evaluate(contexts,name,offset,damage):
    streams,tapes = [],{}
    for t,c in sorted(contexts.items()):
        frame = crossings(c,strategy_for(name),0)
        streams.append(frame)
        quality = {d:(r.A20,r.Q0) for d,r in zip(c['days'].index,c['days'].itertuples())}
        tapes[t] = Tape(c['standard'],frame,quality)
    daily,events = [],[]
    for t,b in tapes.items():
        for i,day in enumerate(b.days):
            at = day+END+STEP
            if damage and (at>damage[0] or (at==damage[0] and not damage[1])):
                continue
            record,event = row(tapes,t,i,name,offset)
            daily.append(record)
            if event:
                events.append(event)
    return dict(crossings=pd.concat([x for x in streams if len(x)] or streams[:1],ignore_index=True),
        evening=pd.DataFrame(daily,columns=EVENING),events=pd.DataFrame(events,columns=EVENTS))
