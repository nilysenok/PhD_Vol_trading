"""First implementation. Append FULL sessions only after evaluating today's 11:00."""
from collections import defaultdict,deque
from datetime import timedelta

from r05_adapter import START,TRADE,END,PAPERS,require
from .schema import DAY,Window,Range,Touch,Signal,Snapshot,BAN


def micros(t):
    return ((t.hour*60+t.minute)*60+t.second)*1000000+t.microsecond


def slots(src,a,b):
    return {1+(v-36000000000)//600000000:i
            for i in range(a,b)
            if 36000000000<=(v:=micros(src['vremya'][i]))<=63600000000 and not v%600000000}


def merge(ranges):
    top=max(r.high for r in ranges)
    bot=min(r.low for r in ranges)
    return Range(top,bot,ranges[-1].close,
                 next(r.hi0 for r in ranges if r.high==top),
                 next(r.hi1 for r in reversed(ranges) if r.high==top),
                 next(r.lo0 for r in ranges if r.low==bot),
                 next(r.lo1 for r in reversed(ranges) if r.low==bot),ranges[-1].end)


def bounds(read,a,b):
    hi=lo=None
    for i in range(a,b):
        x,y=read('high',i),read('low',i)
        if hi is None or x>hi:
            hi,h0=x,i
        if x==hi:
            h1=i
        if lo is None or y<lo:
            lo,l0=y,i
        if y==lo:
            l1=i
    return Range(hi,lo,read('close',b-1),h0,h1,l0,l1,b-1)


def trace(h,op,pre,cs,ls,hs):
    def rel(x):
        return (x>h)-(x<h)
    def bits(seq):
        return sum(1<<j for j,x in enumerate(seq) if x>h)
    j=run=initial=repeat=0
    for i,v in enumerate(cs,1):
        if v>h:
            if not j:
                j=i
            elif not run:
                repeat+=1
            run+=1
            if not repeat:
                initial=run
        else:
            run=0
    q=op[1]<=h and 0<j<=5 and cs[j]>h and cs[-1]>h
    return Touch(bits(cs),bits(ls),bits(hs),j,initial,run,repeat,rel(op[1]),
                 rel(op[0]),tuple(map(rel,pre)),q)


def recover(cs,h,j):
    if cs[0]>h:
        return False
    r=next((k for k,v in enumerate(cs,1) if v>h),None)
    return r is not None and r<j


def observe(read,src,ban,d,today,previous,own,groups,archive,old):
    prior=tuple(archive.get(day,(0,None))[1] for day in previous)
    cores=tuple(archive.get(day,(0,None))[0] for day in previous)
    mask=int(len(previous)<2)
    for i in range(2):
        if len(previous)<=i or len(own)<=i or previous[i]!=own[i]:
            mask|=2<<i
        if len(cores)<=i or cores[i]!=47:
            mask|=8<<i
    if not prior or not prior[0] or prior[0].high<=prior[0].low:
        mask|=32
    windows=[]
    for j,g in enumerate(groups):
        counts=tuple(archive.get(x,(0,))[0] for x in g)
        ok=bool(g) and all(counts)
        if not g:
            mask|=64<<(j%2)
        elif not ok:
            mask|=256
        windows.append(Window(g,counts,merge([archive[x][1] for x in g]) if ok else None))
    start,core=today
    prefix=sum(1<<(i-1) for i in core if i<=6)
    zero=sum(1<<(i-1) for i in core if i<=6 and not src['volume'][core[i]])
    cs=tuple(read('close',core[i]) if i in core else None for i in range(1,7))
    entry=micros(src['vremya'][start]) if start is not None else -1
    if not 0<=entry<=36000000000:
        mask|=512
        entry=-1
    if prefix!=63:
        mask|=1024
    if 6 in core and ban[core[6]]:
        mask|=BAN
    op=(read('open',start) if entry>=0 else None,read('open',core[1]) if 1 in core else None)
    pre=tuple(read('close',k) for k in range(start,core[1])) if 1 in core else ()
    fields=(previous,own,prior,cores,tuple(windows),prefix,zero,entry,op,pre,cs,mask)
    if mask&~BAN:
        return Signal(Snapshot(*fields))
    e,f=prior
    w,m,wr,mr=[t.prices for t in windows]
    levels=(e.high,w.high,w.pivot,m.high,wr.high,wr.pivot,mr.high,max(e.high,f.high),e.close)
    ls,hs=[tuple(read(k,core[i]) for i in range(1,7)) for k in ('low','high')]
    def visit(h):
        return trace(h,op,pre,cs,ls,hs)
    touches=tuple(map(visit,levels))
    u,a,t,month,ar,tr,mr,joint,p=touches
    q=u.q
    choices=(q,a.q,q and recover(cs,levels[2],u.j),q and cs[-1]>m.high,
             op[1]<=w.high and 0<a.j<=5,q and cs[0]<=w.pivot<e.high,
             ar.q,q and recover(cs,levels[5],u.j),q and cs[-1]>levels[6],
             joint.q,q and recover(cs,e.close,u.j),q and cs[-1]>levels[7])
    flags=tuple(k for k,v in zip(DAY,choices) if v)
    prior_flags=[]
    for k,h in enumerate(old):
        if h is None:
            prior_flags.append((None,None))
        else:
            truth=visit(h).q if k==0 else q and (recover(cs,h,u.j) if k==1 else cs[-1]>h)
            prior_flags.append((h,truth))
    return Signal(Snapshot(*fields,levels,touches,tuple(prior_flags)),flags,() if mask else flags)


def scan(feed,lo=TRADE.date(),hi=END.date(),papers=PAPERS,shadow=True):
    require(feed.panel.role=='author' and START.date()<=lo<=hi<=END.date(),'author input')
    past=[]
    weeks,months=defaultdict(list),defaultdict(list)
    own={p:deque(maxlen=2) for p in papers}
    modes=(False,True) if shadow else (False,)
    history={(p,b):{} for p in papers for b in modes}
    d=START.date()
    last=((),())
    while d<=hi:
        active=feed.panel.days.get(d,{})
        idx={p:slots(feed.panel.sources[p],a,z) for p,(a,z) in active.items()}
        monday=d-timedelta(days=d.weekday())
        first=d.replace(day=1)
        if d.weekday()<5:
            week=tuple(weeks[monday-timedelta(days=7)]) if monday-timedelta(days=7)>=START.date() else ()
            month=tuple(months[(first-timedelta(days=1)).replace(day=1)]) if first>START.date() else ()
            if d>=lo:
                groups=(week,month,tuple(past[-len(week):]) if week else (),
                        tuple(past[-len(month):]) if month else ())
                previous=tuple(past[-2:][::-1])
                for p in papers:
                    today=active.get(p,(None,None))[0],idx.get(p,{})
                    signals=[]
                    for b in modes:
                        book=history[p,b]
                        old=[]
                        for g,now in zip(last,groups):
                            ok=g and g!=now and all(book.get(k,(0,))[0] for k in g)
                            old.append(merge([book[k][1] for k in g]) if ok else None)
                        levels=(old[0].high if old[0] else None,old[0].pivot if old[0] else None,
                                old[1].high if old[1] else None)
                        signals.append(observe(feed.read(p,b),feed.panel.sources[p],
                                               feed.panel.required[p],d,today,previous,tuple(own[p]),
                                               groups,book,levels))
                    yield d,p,*signals
            if any(idx.values()):
                past.append(d)
                weeks[monday].append(d)
                months[first].append(d)
                last=(week,month)
        for p,(a,z) in active.items():
            if p in own:
                own[p].appendleft(d)
                for b in modes:
                    history[p,b][d]=len(idx[p]),bounds(feed.read(p,b),a,z)
        d+=timedelta(days=1)
