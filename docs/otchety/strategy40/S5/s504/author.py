"""Chronological scan. Direct pair distances, signed changes and width comparisons."""
from fractions import Fraction as Q
from itertools import combinations
import math
import sys
from conditional.schedule05 import Decision, address
from r05_adapter import require, PAPERS
from s504.schema import Result, Snapshot, DAY, SPLIT, valid, verify


def possible(low,h,m):
    """First raw decimal float strictly above the observed low."""
    a=m*low
    if h<=0 or a>=Q(str(sys.float_info.max)):
        return False
    x=float(a)
    require(Q(str(x))==a,'not a raw low')
    y=math.nextafter(x,math.inf)
    return math.isfinite(y) and Q(str(y))<a+m*h


def neighbours(p,tapes):
    masks=[0,0,0]
    full=0
    changes=[]
    for i,other in enumerate(PAPERS):
        if p==other:
            continue
        tape=tapes[other]
        points=[]
        for j,k in enumerate((0,7,14)):
            if tape[k] and tape[k].volume:
                masks[j]|=1<<i
                points.append(tape[k].close)
        if len(points)==3:
            a,b,c=points
            changes.append((b/a-1,c/b-1))
            if all(row and row.volume for row in tape[:15]):
                full|=1<<i
    def stats(i):
        distances=[abs(a[i]-b[i]) for a,b in combinations(changes,2)]
        return (sum(distances,Q())/(len(distances) or 1),distances.count(0),
                sum(x[i]==0 for x in changes))
    g1,s1,f1=stats(0)
    g2,s2,f2=stats(1)
    n=len(changes)
    return dict(m1=masks[0],m8=masks[1],m15=masks[2],mask=masks[0]&masks[1]&masks[2],
                continuous=full,n=n,g1=float(10000*g1),g2=float(10000*g2),
                same1=s1,same2=s2,flat1=f1,flat2=f2,
                spread=1+int(10000*g2>10) if n>=12 and g1 and g2 else 0,
                shrink=(g2<g1)-(g2>g1))


def evaluate(p,tapes,t,m,shadow,lag):
    b=tapes[p]
    u=max(x.high for x in b[1:15])
    last=b[-1].close
    delta=[v.close-w.close for w,v in zip(b,b[1:15])]
    distance=sum(map(abs,delta))
    er=sum(delta)/distance if distance else Q()
    atr=sum(max(v.high,w.close)-min(v.low,w.close) for w,v in zip(b,b[1:15]))/14
    a=10000*atr/u
    dep=10000*(last/u-1)
    def side(ds,bars):
        up=[q for q in ds if q>0]
        down=[-q for q in ds if q<0]
        return sum(up,Q()),sum(down,Q()),len(up),len(down),max(x.high for x in bars),min(x.low for x in bars)
    p1,n1,u1,d1,hi1,lo1=side(delta[:7],b[1:8])
    p2,n2,u2,d2,hi2,lo2=side(delta[7:],b[8:15])
    w1,w2=hi1-lo1,hi2-lo2
    h,l=hi2-hi1,lo2-lo1
    higher=w1>0 and h>0
    grid='NA'
    if higher:
        grid='SHADOW' if shadow else 'OPEN' if possible(lo1,h,m) else 'EMPTY'
    others=neighbours(p,tapes)
    def sign(v):
        return (v>0)-(v<0)
    snap=Snapshot(t=t,zero=sum(1<<i for i,v in enumerate(b) if not v.volume),
                  u=float(u),close=float(last),d=float(dep),depth=1+sum(dep>q for q in (25,50,100)),
                  atr=float(atr),a=float(a),band=1+sum(a>x for x in (15,20,30)) if a>=10 else 0,
                  er=float(er),efficiency=0 if not distance else 1+int(er>0)+int(er>=Q(3,10)),
                  p1=float(p1),n1=float(n1),p2=float(p2),n2=float(n2),
                  up1=u1,down1=d1,up2=u2,down2=d2,impulse=sign(p2-p1),easing=sign(n1-n2),
                  acceleration=sign((p2-n2)-(p1-n1)),w1=float(w1),w2=float(w2),
                  h=float(h),l=float(l),higher=higher,lift=sign(l),wider=sign(w2-w1),grid=grid,
                  **others)
    rules={}
    def emit(k,failed=''):
        rules[k]=Decision(failed or 'ELIGIBLE',t,t,0 if failed else t+lag)
    low='LOW_ATR' if a<10 else ''
    emit('Q')
    emit('T',low)
    at=low or ('PANEL' if snap.n<12 else '')
    emit('AT',at)
    emit('A',at or ('NO_SHRINK' if snap.shrink<=0 else ''))
    base=low or ('NO_SWING' if not p1 or not n1 else '')
    emit('BA',base or ('NO_ACCEL' if p2-n2<=p1-n1 else ''))
    emit('BI',base or ('WEAKER_UP' if p2<p1 else ''))
    emit('BN',base or ('NO_EASING' if n2>=n1 else ''))
    emit('B',base or ('WEAKER_UP' if p2<p1 else 'NO_EASING' if n2>=n1 else ''))
    ch=low or ('FLAT_FIRST' if not w1 else 'NO_HIGH' if h<=0 else '')
    emit('CH',ch)
    emit('CX',ch or ('NO_WIDEN' if w2<=w1 else ''))
    emit('CL',ch or ('NO_LIFT' if l<=0 else ''))
    emit('C',ch or ('NO_WIDEN' if w2<=w1 else 'NO_LIFT' if l<=0 else ''))
    return snap,rules


def scan(bars,day,lag=2,shadow=False):
    valid(bars,day,lag)
    tape={(b.ticker,b.time):b for b in bars}
    picked={}
    flags={p:[] for p in PAPERS}
    for t in (16,32):
        clocks=[address(day,k) for k in range(t-15,t+1)]
        tapes={p:[tape.get((p,i)) for i in clocks] for p in PAPERS}
        for p,b in tapes.items():
            code='MISSING' if None in b else 'Q' if b[15].close>max(x.high for x in b[1:15]) else 'NO_BREAK'
            flags[p].append(code)
            if code=='Q' and p not in picked:
                m=100 if p=='IRAO' and day>=SPLIT else 1
                picked[p]=evaluate(p,tapes,t,m,shadow,lag)
    out={}
    for p in PAPERS:
        f,d=picked.get(p,(Snapshot(),dict.fromkeys(DAY,Decision('NO_EVENT'))))
        out[p]=Result(f,d,tuple(flags[p]))
        verify(out[p],lag,p)
    return out
