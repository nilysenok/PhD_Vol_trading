"""Independent integer lattice for windows and fixed-point price comparisons."""
from decimal import Decimal
from fractions import Fraction as Q
from math import lcm
import struct
from r05_adapter import PAPERS,require
from s503.schema import valid
from s505.schema import DAY,Snapshot,Signal,verify


def zone(price,anchor):
    n=(price-anchor)*10000
    return sum((n>bound*anchor)-(n< -bound*anchor) for bound in (0,25,50,100))


def adjacent(h,u,zone_id,scale):
    if zone(h,u)!=zone_id:
        return False
    raw=h*scale
    x=float(raw)
    require(Q(Decimal(repr(x)))==raw,'not an original quote')
    bits=int.from_bytes(struct.pack('>d',x),'big')
    if bits>=0x7fefffffffffffff:
        return False
    y=struct.unpack('>d',(bits+1).to_bytes(8,'big'))[0]
    return zone(Q(Decimal(repr(y))),u*scale)==zone_id


def rights(a,f):
    if not f.t or f.missing:
        return ()
    yes={'M':True,'N':False,'MA':a,'MB':not a,'OA':a and f.old,'OB':not a and f.old,
         'A':a and f.local,'B':not a and f.local,'L':f.local,'CP':bool(f.dips and f.local),
         'CH':f.record,'C':bool(f.record and f.dips)}
    return tuple(k for k in DAY if yes[k])


def price(t,rows,m,shadow):
    v=[rows[k] for k in range(t-3,t+12)]
    scale=lcm(*(x.denominator for b in v if b for x in (b.high,b.close,b.low)))
    def units(x):
        return x.numerator*(scale//x.denominator)
    u=units(max(b.high for b in v[:3]))
    low=units(min(b.low for b in v[:3]))
    pivot3=u+low+units(v[2].close)
    close=units(v[3].close)
    miss=sum(2**i for i,b in enumerate(v) if not b)
    phase='MISSING'
    if v[4]:
        phase='CONFIRM' if units(v[4].close)>u else 'CANCEL'
    more={}
    if not miss:
        z=units(v[-1].close)
        new=units(max(b.high for b in v[-4:-1]))
        start=units(max(b.high for b in v[3:-4]))
        record=all(z>units(b.high) for b in v[:-1])
        d=zone(z,u)
        step=Q(m,scale)
        more=dict(v=new/scale,w=start/scale,z=z/scale,end=(z-u)*10000/u,
                  local_depth=(z-new)*10000/new,band=d,record=record,old=z>u,local=z>new,
                  low_v=float(min(b.low for b in v[-4:-1])),
                  grid_v=not shadow and adjacent(new,u,d,step),
                  grid_w=not shadow and start>new and min(z-u,z-new)>0
                  and adjacent(start,u,d,step))
    return Snapshot(t=t,missing=miss,
                    zero=sum(2**i for i,b in enumerate(v) if b and b.volume==0),
                    bans=sum(2**i for i,b in enumerate(v) if b and b.forbidden),
                    dips=sum(2**i for i,b in enumerate(v[4:11]) if b and 3*units(b.close)<pivot3),
                    phase=phase,u=u/scale,f=low/scale,pivot=pivot3/(3*scale),q=close/scale,
                    initial=(close-u)*10000/u,depth=zone(close,u),**more)


def scan(bars,day,lag=2,shadow=False):
    valid(bars,day,lag)
    stripes={k:[None]*55 for k in PAPERS}
    for b in bars:
        i=(b.time.hour-10)*6+b.time.minute//10+1
        stripes[b.ticker][i]=b
    result={}
    for p,rows in stripes.items():
        states=[]
        for j in range(2,8):
            triple=rows[j:j+3]
            q=rows[j+3]
            states.append('MISSING' if not q or not all(triple) else
                          'FLAT' if all(b.high==b.low==triple[0].low for b in triple) else
                          'Q' if all(q.close>b.high for b in triple) else 'NO_BREAK')
        f=Snapshot()
        if 'Q' in states:
            m=100 if p=='IRAO' and day.isoformat()>='2015-01-20' else 1
            f=price(5+states.index('Q'),rows,m,shadow)
        answer=Signal(f,tuple(states),rights(True,f),rights(False,f))
        verify(answer)
        result[p]=answer
    return result
