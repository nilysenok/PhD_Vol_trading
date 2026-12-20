"""Independent implementation. Calendar joins, integer threshold vectors, bit patterns."""
from bisect import bisect_left
from datetime import datetime,time,timedelta
from fractions import Fraction as Q
from functools import lru_cache
from math import gcd

import pandas as pd

from r05_adapter import START,TRADE,END,PAPERS,require
from .schema import Range,Window,Touch,Signal,Snapshot


def month_back(d):
    return d.replace(day=1)-timedelta(days=1)


def lists(d,common):
    last=bisect_left(common,d)
    monday=d-timedelta(days=d.isoweekday()-1)
    upper=d.replace(day=1)
    finished=[]
    rolling=[]
    for a,b in [(monday-timedelta(weeks=1),monday),(month_back(d).replace(day=1),upper)]:
        days=tuple(common[bisect_left(common,a):bisect_left(common,b)]) if a>=START.date() else ()
        finished.append(days)
        rolling.append(tuple(common[last-len(days):last]))
    return tuple(finished+rolling)


def as_integers(values):
    unit=1
    for v in values:
        unit=unit*v.denominator//gcd(unit,v.denominator)
    return tuple(v.numerator*(unit//v.denominator) for v in values)


def classify(prices,openings,before,ends,floor,ceiling,old):
    width=len(before)
    flat=as_integers((*prices,*openings,*ends,*floor,*ceiling,*before,
                      *(x if x is not None else Q(0) for x in old)))
    o,start=flat[9:11]
    cs=flat[11:17]
    mins,maxes=flat[17:23],flat[23:29]
    extra=flat[29:29+width]
    def side(x,h):
        return 0 if x==h else -1 if x<h else 1
    def mask(items,h):
        return int(''.join('1' if x>h else '0' for x in reversed(items)),2)
    def single(h):
        bits=mask(cs,h)
        places=('{:06b}'.format(bits))[::-1]
        runs=[s for s in places.split('0') if s]
        first=places.find('1')+1
        passed=start<=h and bits>=32 and first>0 and bool(bits>>first&1)
        return Touch(bits,mask(mins,h),mask(maxes,h),first,len(runs[0]) if runs else 0,
                     len(places)-len(places.rstrip('1')),max(len(runs)-1,0),
                     side(start,h),side(o,h),tuple(side(v,h) for v in extra),passed)
    hits=tuple(map(single,flat[:9]))
    q,a,t,m,r,b,w,h,p=hits
    def back(x):
        return q.q and 1<x.j<q.j
    choices=[]
    if q.q:
        choices.append('Q')
    if a.q:
        choices.append('A')
    if back(t):
        choices.append('B')
    if q.q and m.above&32:
        choices.append('C')
    if a.opened<=0 and 1<=a.j<6:
        choices.append('AJ')
    if q.q and not t.above&1 and flat[2]<flat[0]:
        choices.append('BY')
    if r.q:
        choices.append('AR')
    if back(b):
        choices.append('BR')
    if q.q and w.above&32:
        choices.append('CR')
    if h.q:
        choices.append('A2')
    if back(p):
        choices.append('B2')
    if q.q and h.above&32:
        choices.append('C2')
    old_flags=[]
    for i,lev in enumerate(old):
        if lev is None:
            old_flags.append((None,None))
        else:
            changed=single(flat[-3+i])
            old_flags.append((lev,(changed.q,back(changed),q.q and changed.above>=32)[i]))
    return hits,tuple(choices),tuple(old_flags)


def lookup(feed,p,index,shadow):
    read=feed.read(p,shadow)
    @lru_cache(maxsize=2400)
    def daily(d):
        if d not in index:
            return None
        a,b,core=index[d]
        highs=[read('high',j) for j in range(a,b)]
        lows=[read('low',j) for j in range(a,b)]
        h,l=max(highs),min(lows)
        return Range(h,l,read('close',b-1),a+highs.index(h),b-1-highs[::-1].index(h),
                     a+lows.index(l),b-1-lows[::-1].index(l),b-1)
    @lru_cache(maxsize=256)
    def window(days):
        counts=tuple(len(index[d][2]) if d in index else 0 for d in days)
        if not counts or min(counts)==0:
            return Window(days,counts,None)
        ranges=[daily(d) for d in days]
        top=lambda r:r.high
        bottom=lambda r:r.low
        first=max(ranges,key=top)
        least=min(ranges,key=bottom)
        last=ranges[-1]
        extent=Range(first.high,least.low,last.close,first.hi0,max(ranges[::-1],key=top).hi1,
                     least.lo0,min(ranges[::-1],key=bottom).lo1,last.end)
        return Window(days,counts,extent)
    return daily,window


def evaluate(feed,p,d,prev,own,days,old,idx,shadow,functions):
    read=feed.read(p,shadow)
    daily,window=functions
    spans=tuple(map(window,days))
    prior=tuple(map(daily,prev))
    counts=tuple(len(idx[t][2]) if t in idx else 0 for t in prev)
    raw=feed.panel.sources[p]
    a,_,cur=idx.get(d,(None,None,{}))
    zero=prefix=0
    close=[]
    for k in range(6):
        j=cur.get(k+1)
        if j is not None:
            prefix|=2**k
            if raw['volume'][j]==0:
                zero|=2**k
            close.append(read('close',j))
        else:
            close.append(None)
    t0=-1
    op=None
    if a is not None and raw['vremya'][a].time()<=time(10):
        t0=(raw['vremya'][a]-datetime.combine(d,time()))//timedelta(microseconds=1)
        op=read('open',a)
    pair=(op,read('open',cur[1]) if 1 in cur else None)
    pre=tuple(map(lambda j:read('close',j),range(a,cur[1]))) if 1 in cur else ()
    reasons=[len(prev)!=2,not (prev and own and prev[0]==own[0]),
             not (len(own)==len(prev)==2 and own[-1]==prev[-1]),
             not counts or counts[0]<47,len(counts)<2 or counts[1]<47,
             not prior or not prior[0] or prior[0].high==prior[0].low,
             not days[0],not days[1],any(0 in w.cores for w in spans),
             op is None,None in close,6 in cur and bool(feed.panel.required[p][cur[6]])]
    mask=sum(2**i for i,v in enumerate(reasons) if v)
    cs=tuple(close)
    args=(prev,own,prior,counts,spans,prefix,zero,t0,pair,pre,cs,mask)
    if any(reasons[:-1]):
        return Signal(Snapshot(*args))
    e,f=prior
    w,m,r,z=[t.prices for t in spans]
    pivot=lambda a:sum(a[:3],Q())*Q(1,3)
    lev=(e.high,w.high,pivot(w),m.high,r.high,pivot(r),z.high,max(f.high,e.high),e.close)
    ww,mm=[window(y).prices if y and y!=now else None for y,now in zip(old,days)]
    last=(ww.high if ww else None,pivot(ww) if ww else None,mm.high if mm else None)
    floor,cap=[tuple(read(k,cur[i]) for i in range(1,7)) for k in ('low','high')]
    events,found,history=classify(lev,pair,pre,cs,floor,cap,last)
    return Signal(Snapshot(*args,lev,events,history),found,found if mask==0 else ())


def scan(feed,lo=TRADE.date(),hi=END.date(),papers=PAPERS,shadow=True):
    require(feed.panel.role=='independent' and START.date()<=lo<=hi<=END.date(),'peer input')
    indexes={p:{} for p in papers}
    observed=set()
    for d,active in feed.panel.days.items():
        if d>hi:
            continue
        stamps={datetime.combine(d,time(10))+timedelta(minutes=10*k):k+1 for k in range(47)}
        for p,(i,j) in active.items():
            raw=feed.panel.sources[p]['vremya']
            core={stamps[raw[k]]:k for k in range(i,j) if raw[k] in stamps}
            if core and d.isoweekday()<=5:
                observed.add(d)
            if p in indexes:
                indexes[p][d]=i,j,core
    common=sorted(observed)
    native={p:sorted(indexes[p]) for p in papers}
    modes=(False,True) if shadow else (False,)
    caches={(p,b):lookup(feed,p,indexes[p],b) for p in papers for b in modes}
    for d in pd.bdate_range(lo,hi).date:
        def two(ds):
            cut=bisect_left(ds,d)
            return tuple(reversed(ds[max(0,cut-2):cut]))
        dates=two(common)
        past=lists(dates[0],common)[:2] if dates else ((),())
        current=lists(d,common)
        for p in papers:
            args=feed,p,d,dates,two(native[p]),current,past,indexes[p]
            signals=[evaluate(*args,b,caches[p,b]) for b in modes]
            yield d,p,*signals
