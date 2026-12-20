"""First crossing, rational arithmetic, progressively available prefixes."""
from datetime import date
from fractions import Fraction as Q
import math
from conditional.schedule05 import address
from r05_adapter import PAPERS,require
from s503.schema import valid
from s505.schema import DAY,SLOTS,Signal,Snapshot,verify


def band(r):
    if not r:
        return 0
    return (1 if r>0 else -1)*(1+sum(abs(r)>k for k in (25,50,100)))


def spans(h,u,b,m):
    raw=h*m
    require(Q(str(float(raw)))==raw,'not a raw price')
    nxt=math.nextafter(float(raw),math.inf)
    return (math.isfinite(nxt) and band(10000*(h/u-1))==b and
            band(10000*(Q(str(nxt))/(m*u)-1))==b)


def choose(f,state):
    out=[]
    for name in DAY:
        if f.missing or name=='N':
            continue
        if name in ('MA','OA','A') and state!='X':
            continue
        if name in ('MB','OB','B') and state!='Y':
            continue
        if name in ('OA','OB') and not f.old:
            continue
        if name in ('A','B','L','CP') and not f.local:
            continue
        if name in ('CH','C') and not f.record:
            continue
        if name in ('CP','C') and not f.dips:
            continue
        out.append(name)
    return tuple(out)


def evaluate(tape,t,u,low,pivot,m,shadow):
    segment=[tape.get(j) for j in range(t-3,t+12)]
    close=segment[3].close
    delta=10000*(close/u-1)
    first=segment[4]
    missing=zero=bans=dips=0
    for i,b in enumerate(segment):
        if b is None:
            missing|=1<<i
        else:
            if not b.volume:
                zero|=1<<i
            if b.forbidden:
                bans|=1<<i
            if 4<=i<=10 and b.close<pivot:
                dips|=1<<(i-4)
    phase='MISSING' if first is None else 'CANCEL' if first.close<=u else 'CONFIRM'
    facts=dict(t=t,missing=missing,zero=zero,bans=bans,dips=dips,phase=phase,
               u=float(u),f=float(low),pivot=float(pivot),q=float(close),initial=float(delta),
               depth=band(delta))
    if not missing:
        w=max(b.high for b in segment[3:11])
        v=max(b.high for b in segment[11:14])
        z=segment[14].close
        d=10000*(z/u-1)
        b=band(d)
        facts.update(v=float(v),w=float(w),z=float(z),end=float(d),local_depth=float(10000*(z/v-1)),
                     band=b,old=z>u,local=z>v,record=z>max(w,v),low_v=float(min(
                         x.low for x in segment[11:14])),
                     grid_v=not shadow and spans(v,u,b,m),
                     grid_w=not shadow and z>max(u,v) and w>v and spans(w,u,b,m))
    return Snapshot(**facts)


def scan(bars,day,lag=2,shadow=False):
    valid(bars,day,lag)
    clocks={address(day,k):k for k in range(1,22)}
    tapes={p:{} for p in PAPERS}
    for b in bars:
        if b.time in clocks:
            tapes[b.ticker][clocks[b.time]]=b
    answers={}
    for p,tape in tapes.items():
        first=None
        flags=[]
        for t in SLOTS:
            if any(k not in tape for k in range(t-3,t+1)):
                flags.append('MISSING')
                continue
            u=max(tape[k].high for k in range(t-3,t))
            low=min(tape[k].low for k in range(t-3,t))
            if low==u:
                flags.append('FLAT')
            elif tape[t].close<=u:
                flags.append('NO_BREAK')
            else:
                flags.append('Q')
                if first is None:
                    pivot=(low+u+tape[t-1].close)/3
                    m=100 if p=='IRAO' and day>=date(2015,1,20) else 1
                    first=evaluate(tape,t,u,low,pivot,m,shadow)
        f=first or Snapshot()
        q=Signal(f,tuple(flags),choose(f,'X') if first else (),choose(f,'Y') if first else ())
        verify(q)
        answers[p]=q
    return answers
