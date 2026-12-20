"""Prior joins by strict lower bounds on two independent arrays of observed dates."""
from bisect import bisect_left
from datetime import datetime,time,timedelta
from functools import lru_cache
import pandas as pd

from r05_adapter import TRADE,END,PAPERS
from s506.schema import Snapshot,Signal
from s506.grid import peer as check_open


def elapsed(t):
    return int((t-datetime.combine(t.date(),time())).total_seconds())


def compare(a,b):
    lhs=a.numerator*b.denominator
    rhs=b.numerator*a.denominator
    return 0 if lhs==rhs else 1 if lhs>rhs else -1


def observe(feed,p,d,prev,mine,bars,shadow,test):
    read=feed.read(p,shadow)
    raw=feed.panel.sources[p]
    fields={}
    for labels,dates in [(('own_e','own_f'),mine),(('e','f'),prev)]:
        fields.update(zip(labels,map(str,dates)))
    invalid=[len(prev)!=2,not (prev and mine and mine[0]==prev[0]),
             not (len(prev)==len(mine)==2 and mine[-1]==prev[-1])]
    ranges=[]
    for name,i in [('e',0),('f',1)]:
        info=bars.get(prev[i]) if len(prev)>i else None
        ranges.append(info)
        invalid.append(not info or len(info[1])<47)
        if info:
            full,core=info
            fields['full_'+name]=len(full)
            fields['core_'+name]=len(core)
            fields['zeros_'+name]=sum(not raw['volume'][j] for j in full)
            fields['last_'+name]=elapsed(raw['vremya'][full[-1]])
    x,y=ranges
    if y:
        h=read('high',max(y[0],key=raw['high'].__getitem__))
        fields['h']=float(h)
    if x:
        l=read('low',min(x[0],key=raw['low'].__getitem__))
        u=read('high',max(x[0],key=raw['high'].__getitem__))
        b=read('close',x[0][-1])
        fields.update(l=float(l),u=float(u),p=float(b))
        if 47 in x[1]:
            fields['prev_close']=float(read('close',x[1][47]))
    invalid.append(not x or compare(l,u)!=-1)
    records,idx=bars.get(d,([],{}))
    morning=bool(records) and raw['vremya'][records[0]].time()<=time(10)
    invalid.append(not morning)
    if morning:
        o=read('open',records[0])
        fields.update(open_time=elapsed(raw['vremya'][records[0]]),o=float(o))
    prefix=[idx.get(i) for i in range(1,13)]
    invalid.append(None in prefix)
    if prefix[0] is not None:
        fields['open1']=float(read('open',prefix[0]))
    fields['current']=sum(2**j for j,k in enumerate(prefix) if k is not None)
    fields['zero']=sum(2**j for j,k in enumerate(prefix) if k is not None and raw['volume'][k]==0)
    local=prefix[6:10]
    if None not in local:
        v=read('high',max(local,key=raw['high'].__getitem__))
        bottom=read('low',min(local,key=raw['low'].__getitem__))
        fields.update(v=float(v),local_low=float(bottom))
    invalid.append(None in local or compare(v,bottom)==0)
    fields['ban']=prefix[-1] is not None and bool(feed.panel.required[p][prefix[-1]])
    invalid.append(fields['ban'])
    fields['missing']=sum(2**i for i,r in enumerate(invalid) if r)
    if any(invalid[:-1]):
        return Signal(Snapshot(**fields),())
    cs=[read('close',i) for i in prefix]
    a,m=cs[0],cs[5]
    ten,r,s=cs[-3:]
    z=r if compare(r,s)<0 else s
    w=u if compare(u,h)>0 else h
    def pct(a,b):
        return (a-b)*10000/b
    def code(a,b):
        return 1+sum(abs(a-b)*10000>n*b for n in (10,50))
    g=code(o,b)
    lo,hi=[min(map(lambda k:read(field,k),prefix[-2:])) for field in ('low','high')]
    l10,h10=read('low',prefix[9]),read('high',prefix[9])
    ca,cl,ch,free,locked,forced=test(100 if p=='IRAO' and str(d)>='2015-01-20' else 1,
                                    shadow,b,g,u,h,l,v,lo,hi)
    above=cross=last=prior=0
    for i,close in enumerate(cs[:10],1):
        if compare(close,u)>0:
            prior|=2**i
        if i<=6:
            today=compare(close,b)>0
            if today:
                above+=2**i
                if i>1 and not last:
                    cross+=2**i
            last=today
    for name,price in [('gates11',r),('gates12',s)]:
        fields[name]=sum(k for k,t in [(1,v),(2,w),(4,b),(8,u)] if compare(price,t)==1)
    fields.update(c1=float(a),c6=float(m),c10=float(ten),c11=float(r),c12=float(s),
                  w=float(w),z=float(z),low10=float(l10),high10=float(h10),low_z=float(lo),
                  high_z=float(hi),g=g,d=code(z,v) if compare(z,v)>0 else 0,
                  above=above,crossings=cross,first=(cross&-cross).bit_length()-1 if cross else 0,
                  prior_u=prior,ol=compare(o,l),op=compare(o,b),ou=compare(o,u),
                  ow=compare(o,w),hu=compare(h,u),lp=compare(l,b),pu=compare(b,u),
                  one=compare(a,b),six=compare(m,b),ten=compare(ten,u),
                  gap=float(pct(o,b)),depth=float(pct(z,v)),min_gap=float(pct(min(cs[:6]),b)),
                  end_gap=float(pct(m,b)),local_free=free,local_fixed=locked,forced=forced,
                  can_a=ca,can_l=cl,can_h=ch,can_j=compare(l10,u)<=0 and compare(h10,u)>0)
    snap=Snapshot(**fields)
    if snap.ban:
        return Signal(snap,())
    out=[]
    def both(*levels):
        return all(compare(c,t)>0 for c in (r,s) for t in levels)
    if both(v):
        out.append('Q')
    if both(v,h,u):
        out.append('TA')
        if compare(o,u)>0:
            out.append('AH')
    if compare(o,h)>0 and compare(o,u)>0:
        out.append('GA')
        if 'TA' in out:
            out.append('A')
    if both(v,b):
        out.append('TB')
        if compare(o,b)<0:
            out.append('BY')
    if compare(o,b)<0:
        out.append('GB')
        if 'BY' in out and not above&2 and above&64:
            out.append('B')
    if compare(ten,u)<=0 and both(v,u):
        out.append('TC')
    if compare(l,o)<0 and compare(o,u)<0:
        out.append('GC')
        if 'TC' in out:
            out.append('C')
    return Signal(snap,tuple(out))


def scan(feed):
    dates=set()
    table={p:{} for p in PAPERS}
    test=lru_cache(maxsize=16384)(check_open)
    for d,values in feed.panel.days.items():
        base=datetime.combine(d,time(10))
        plan={base+timedelta(minutes=10*i):i+1 for i in range(47)}
        for p,(a,b) in values.items():
            clock=feed.panel.sources[p]['vremya']
            core={plan[clock[j]]:j for j in range(a,b) if clock[j] in plan}
            table[p][d]=range(a,b),core
            if core and d.weekday()<=4:
                dates.add(d)
    common=sorted(dates)
    own={p:sorted(table[p]) for p in PAPERS}
    def previous(seq):
        limit=bisect_left(seq,d)
        return seq[max(0,limit-2):limit][::-1]
    for d in pd.bdate_range(TRADE,END).date:
        past=previous(common)
        for p in PAPERS:
            args=(feed,p,d,past,previous(own[p]),table[p])
            yield d,p,observe(*args,False,test),observe(*args,True,test)
