"""Two-session C125 witnesses. Daily levels include all preceding STANDARD bars."""
from fractions import Fraction
import json
import pandas as pd
from c114_votes import EVENTS
from c118_sides import EVENING
from c125_spec import CENTRES, strategy_for

SLOT = pd.Timedelta(minutes=1060)
CLOSE = pd.Timedelta(minutes=1070)
FOUR = pd.Timedelta(days=4)


class Tape:
    def __init__(self,frame,common):
        prices = frame.groupby('den').agg({'high':'max','low':'min','close':'last'}).shift()
        piv = (prices.high+prices.low+prices.close)/3.
        self.floor = (prices.low-2*(prices.high-piv)).to_dict()
        self.days = list(prices.index)
        self.previous = dict(zip(self.days[1:],self.days))
        self.quality = {d:(row.A20,row.Q0) for d,row in zip(common.index,common.itertuples())}
        self.slots = {day:{} for day in self.days}
        stamps = frame.vremya
        minute = stamps.dt.hour*60+stamps.dt.minute
        use = (minute.between(600,740)|(minute==1060))&(stamps==stamps.dt.floor('10min'))
        fields = ['den','vremya','bar','open','close','volume','low','R3','Wstd','A14','source_ready']
        for r in frame.loc[use,fields].itertuples(index=False):
            self.slots[r.den][60*r.vremya.hour+r.vremya.minute] = r

    def valid(self,day):
        a,q = self.quality[day]
        return self.slots[day][1060].source_ready and a>0 and q>0

    def complete(self,day,count):
        cells = self.slots[day]
        return (1060 in cells and cells[1060].volume>0 and
                all(i in cells and cells[i].volume>0 for i in range(600,600+10*count,10)))


def weight(cells,k):
    return sum((Fraction(float(cells[600+10*i].volume)) for i in range(k)),Fraction())


def level(row,s):
    return float(row.R3 if s=='S5' else row.Wstd+.6*row.A14)


def breadth(tapes,t,p,d):
    all_names,down = [],[]
    for name,b in tapes.items():
        if name==t or b.previous.get(d)!=p:
            continue
        last,now = b.slots[p].get(1060),b.slots[d].get(600)
        if last and now and last.volume>0 and now.volume>0:
            all_names.append(name)
            if now.open<last.close:
                down.append(name)
    return sorted(all_names),sorted(down)


def reclaim(b,s,p,d,k,diagnostic,w):
    prev,now = b.slots[p],b.slots[d]
    last = prev[1060]
    low = float(b.floor[p] if s=='S5' else last.Wstd-.6*last.A14)
    hit = [now[j] for j in range(600,600+10*k,10) if now[j].low<last.close]
    sold = sum((Fraction(float(r.volume)) for r in hit),Fraction())
    base = weight(prev,k)
    w.update(B=low.hex(),W=float(last.Wstd).hex(),hit=[int(r.bar) for r in hit],
             sold=str(sold),base=str(base))
    if not (last.close<=low and last.close<prev[600].open):
        return 'decline'
    if now[1060].close<=max(last.Wstd,now[600].open):
        return 'reclaim'
    if not diagnostic:
        if not hit:
            return 'touch'
        if 2*sold>=base:
            return 'volume'
    return 'accepted'


def continuation(b,s,p,d,k,diagnostic,w):
    last,now = b.slots[p][1060],b.slots[d]
    border = level(last,s)
    hit = [int(now[j].bar) for j in range(600,600+10*k,10) if now[j].close<=last.close]
    w.update(prev=border.hex(),hit=hit)
    if last.close<=border:
        return 'leader'
    if now[600].open<=last.close:
        return 'gap'
    if now[1060].close<=now[600].open:
        return 'growth'
    return 'accepted' if diagnostic or hit else 'touch'


def participation(tapes,t,s,p,d,offset,diagnostic,w):
    b = tapes[t]
    prev,now = b.slots[p],b.slots[d]
    j0,j1 = weight(prev,3),weight(now,3)
    group,neg = breadth(tapes,t,p,d)
    w.update(prev=str(j0),now=str(j1),all=group,down=neg)
    if now[1060].close<=level(now[1060],s):
        return 'level'
    if now[1060].close<=now[600].open:
        return 'growth'
    if j1<=j0:
        return 'volume'
    if len(group)<8:
        return 'peers'
    num,den = ((3,5),(2,3),(3,4))[offset+1]
    return 'accepted' if diagnostic or den*len(neg)>=num*len(group) else 'breadth'


def observation(tapes,t,day,s,kind,offset,diag):
    b = tapes[t]
    p = b.previous.get(day)
    if p is None or day-p>FOUR:
        return 'previous',''
    k = (3+offset,12+3*offset,3)[kind-1]
    if not b.complete(p,max(3,k) if kind==1 else 3) or not b.complete(day,max(3,k)):
        return 'slots',''
    if not b.valid(p) or not b.valid(day):
        return 'warmup',''
    w = dict(p=p.date().isoformat(),F=level(b.slots[day][1060],s).hex())
    if kind==1:
        reason = reclaim(b,s,p,day,k,diag,w)
    elif kind==2:
        reason = continuation(b,s,p,day,k,diag,w)
    else:
        reason = participation(tapes,t,s,p,day,offset,diag,w)
    return reason,json.dumps(w,sort_keys=True,separators=(',',':'),allow_nan=False)


def family(name):
    if name in CENTRES:
        return int(name[-1]),False
    return {'RECLAIM':1,'GAPUP':2,'OPENFLOW':3}[name[5:-3]],True


def evaluate(contexts,name,offset,damage):
    s = strategy_for(name)
    kind,diag = family(name)
    tapes = {t:Tape(c['standard'],c['days']) for t,c in contexts.items()}
    daily,events = [],[]
    for t,b in sorted(tapes.items()):
        for d in b.days:
            at = d+CLOSE
            if damage and (at>damage[0] or (at==damage[0] and not damage[1])):
                continue
            end = b.slots[d].get(1060)
            reason,stats = observation(tapes,t,d,s,kind,offset,diag)
            ok = reason=='accepted'
            daily.append((t,d,-1 if end is None else end.bar,reason,stats,ok))
            if ok:
                source = f'C125|{s}|{t}|{at.isoformat()}|{name}|{offset}'
                events.append((t,source,s,end.bar,d+SLOT,at,d,True,b.quality[d][1],level(end,s),'ready'))
    return dict(evening=pd.DataFrame(daily,columns=EVENING),events=pd.DataFrame(events,columns=EVENTS))
