"""Chronological FULL stream. Update both previous-day queues only after today's decision."""
from collections import deque
from datetime import timedelta
from functools import lru_cache

from conditional.schedule05 import address
from r05_adapter import PAPERS,TRADE,END
from s506 import grid
from s506.schema import DAY,Snapshot,Signal,scale


def second(t):
    return t.hour*3600+t.minute*60+t.second


def catalog(panel):
    index={}
    for d,active in panel.days.items():
        for p,(i,j) in active.items():
            src=panel.sources[p]
            places={second(t):a for a,t in enumerate(src['vremya'][i:j],i) if not t.microsecond}
            slots={k:places[s] for k in range(1,48) if (s:=35400+600*k) in places}
            index[d,p]=i,j,slots
    return index


def evaluate(feed,index,d,p,previous,own,shadow,reach):
    src=feed.panel.sources[p]
    read=feed.read(p,shadow)
    state={}
    for queue,keys in ((previous,('e','f')),(own,('own_e','own_f'))):
        for day,key in zip(queue,keys):
            state[key]=day.isoformat()
    errs=int(len(previous)<2)
    for j,key in enumerate(('e','f')):
        if j>=len(own) or j>=len(previous) or previous[j]!=own[j]:
            errs|=2<<j
        if j>=len(previous) or (previous[j],p) not in index:
            errs|=8<<j
            continue
        a,b,old=index[previous[j],p]
        state['core_'+key]=len(old)
        state['full_'+key]=b-a
        state['last_'+key]=second(src['vremya'][b-1])
        state['zeros_'+key]=int((src['volume'][a:b]==0).sum())
        if len(old)!=47:
            errs|=8<<j
        mx=read('high',a+int(src['high'][a:b].argmax()))
        if j:
            h=mx
            state['h']=float(h)
        else:
            u=mx
            l=read('low',a+int(src['low'][a:b].argmin()))
            price=read('close',b-1)
            state.update(l=float(l),p=float(price),u=float(u))
            if 47 in old:
                state['prev_close']=float(read('close',old[47]))
    if not state.get('full_e') or l>=u:
        errs|=32
    i,_,slots=index.get((d,p),(None,None,{}))
    if i is None or src['vremya'][i]>address(d,1):
        errs|=64
    else:
        o=read('open',i)
        state.update(o=float(o),open_time=second(src['vremya'][i]))
    state['current']=sum(1<<(k-1) for k in slots if k<=12)
    state['zero']=sum(1<<(k-1) for k,r in slots.items() if k<=12 and not src['volume'][r])
    if 1 in slots:
        state['open1']=float(read('open',slots[1]))
    if state['current']!=4095:
        errs|=128
    if all(k in slots for k in range(7,11)):
        v=max(read('high',slots[k]) for k in range(7,11))
        floor=min(read('low',slots[k]) for k in range(7,11))
        state.update(v=float(v),local_low=float(floor))
        if v==floor:
            errs|=256
    else:
        errs|=256
    if 12 in slots and feed.panel.required[p][slots[12]]:
        errs|=512
        state['ban']=True
    state['missing']=errs
    if errs&511:
        return Signal(Snapshot(**state),())
    c={k:read('close',slots[k]) for k in range(1,13)}
    w=max(h,u)
    z=min(c[11],c[12])
    low10=read('low',slots[10])
    high10=read('high',slots[10])
    zlo,zhi=[min(read(f,slots[j]) for j in (11,12)) for f in ('low','high')]
    state.update(**{'c'+str(i):float(c[i]) for i in [1,6,10,11,12]},
                 low10=float(low10),high10=float(high10),low_z=float(zlo),high_z=float(zhi),
                 w=float(w),z=float(z))
    def sign(a,b):
        return int(a>b)-int(a<b)
    def rate(x,y):
        return 10000*(x/y-1)
    def band(x):
        return 1+int(x>10)+int(x>50)
    def levels(x):
        return sum(1<<j for j,y in enumerate((v,w,price,u)) if x>y)
    cross=[i for i in range(2,7) if c[i-1]<=price<c[i]]
    gap,depth=rate(o,price),rate(z,v)
    g=band(abs(gap))
    ca,cl,ch,free,fixed,forced=reach(scale(p,d),shadow,price,g,u,h,l,v,zlo,zhi)
    state.update(gap=float(gap),depth=float(depth),min_gap=float(rate(min(c[i] for i in range(1,7)),price)),
                 end_gap=float(rate(c[6],price)),g=g,d=band(depth) if depth>0 else 0,
                 above=sum(1<<k for k in range(1,7) if c[k]>price),
                 crossings=sum(1<<k for k in cross),first=cross[0] if cross else 0,
                 prior_u=sum(1<<k for k in range(1,11) if c[k]>u),
                 ol=sign(o,l),op=sign(o,price),ou=sign(o,u),ow=sign(o,w),
                 hu=sign(h,u),lp=sign(l,price),pu=sign(price,u),
                 one=sign(c[1],price),six=sign(c[6],price),ten=sign(c[10],u),
                 gates11=levels(c[11]),gates12=levels(c[12]),
                 local_free=free,local_fixed=fixed,forced=forced,
                 can_a=ca,can_l=cl,can_h=ch,can_j=low10<=u<high10)
    q=z>v
    ga,gb,gc=o>w,o<price,l<o<u
    ta,tb,tc=q and z>w,q and z>price,q and c[10]<=u<z
    keep=[q,ta,ta and o>u,ga,ta and ga,tb,tb and gb,gb,
          tb and gb and c[1]<=price<c[6],tc,gc,tc and gc]
    return Signal(Snapshot(**state),tuple(k for k,y in zip(DAY,keep) if y and not errs))


def scan(feed):
    own={p:deque(maxlen=2) for p in PAPERS}
    past=deque(maxlen=2)
    index=catalog(feed.panel)
    reach=lru_cache(maxsize=16384)(grid.author)
    d=min([*feed.panel.days,TRADE.date()])
    while d<=END.date():
        if d.weekday()<5 and d>=TRADE.date():
            for p in PAPERS:
                args=(feed,index,d,p,past,own[p])
                yield d,p,evaluate(*args,False,reach),evaluate(*args,True,reach)
        any_core=False
        for p in feed.panel.days.get(d,{}):
            own[p].appendleft(d)
            any_core|=bool(index[d,p][2])
        if d.weekday()<5 and any_core:
            past.appendleft(d)
        d+=timedelta(days=1)
