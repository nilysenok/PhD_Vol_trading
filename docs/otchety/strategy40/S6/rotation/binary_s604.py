"""S6-04, 24 closed bars on one integer price grid. No fills or future fields."""
from fractions import Fraction
from math import isfinite
from units01 import require

BRANCHES = "Q LO HA HI ZB HB BOX HC A B C".split()
INDICES = "k below middle first_w first_z a_high a_close b_high b_close".split()
LEVELS = "L M W Z distance".split()
FLAGS = "jump late both_internal a_before b_before".split()
QUOTES = "F U f0 u0 f1 u1 C20 C23".split()


def scaled(values):
    ratios = [float(x).as_integer_ratio() for x in values]
    base = max(d for _,d in ratios)
    return [n*(base//d) for n,d in ratios],base


def solve(tape):
    bars = {}
    last = -1
    for i,o,h,l,c,v in tape:
        require(type(i) is int and last<i<24,"prefix time")
        require(all(isfinite(x) for x in (o,h,l,c,v)) and
                0<l<=min(o,c)<=max(o,c)<=h and v>=0,"OHLCV")
        bars[i] = h,l,c,v
        last = i
    missing = [i for i in range(24) if i not in bars]
    empty = [i for i in bars if not bars[i][-1]]
    out = dict.fromkeys(BRANCHES,False)
    out.update(state="NOT_READY",missing=len(missing),zero=len(empty),
               first_bad=min(missing+empty,default=-1),empty_mask=sum(1<<j for j in empty))
    if missing or empty:
        return out
    h,l,c,v = zip(*bars.values())
    limits = min(l[:12]),max(h[:12]),min(l[18:21]),max(h[18:21]),min(l[21:]),max(h[21:])
    out.update(dict(zip(QUOTES,(*limits,c[20],c[23]))))
    if limits[0]==limits[1]:
        out["state"]="FLAT"
        return out
    values,scale = scaled((*h,*l,*c,*limits))
    peaks,floors,closing = values[:24],values[24:48],values[48:72]
    f,u,f0,u0,f1,u1=values[72:]
    weights,_=scaled(v[:12])
    mass=sum(weights)
    prices=[peaks[i]+floors[i]+closing[i] for i in range(12)]
    cost=sum(a*b for a,b in zip(prices,weights))
    total=sum(prices)
    # Represent L and M with respective denominators 4 and 2.
    lower,mid=3*f+u,f+u
    end=closing[-1]
    k=next((i for i in range(12,24) if 4*closing[i-1]<lower<=4*closing[i]),-1)
    q=k>=0 and closing[k]<u and lower<=4*end<4*u
    lo=q and 2*end<mid
    def first(start,predicate,stop=24):
        return next((i for i in range(start,stop) if predicate(i)),-1) if start>=0 else -1
    below=first(k,lambda i:4*closing[i]<lower)
    middle=first(k,lambda i:2*closing[i]>=mid)
    ha=lo and k<23 and below==middle==-1
    hi=q and 3*mass*lower<4*cost<=12*mass*end
    hb=hi and 3*mass*closing[20]<cost
    zb=q and 9*lower<total<=36*end and closing[20]*36<total
    inside=3*mass*lower<4*cost<12*mass*u and 9*lower<total<36*u
    def narrow(low,high):
        return f<=low<high<=u and 2*(high-low)<=u-f
    box=q and narrow(f0,u0) and narrow(f1,u1)
    hc=box and f0<f1 and u0<u1
    w_hits=[i for i in range(21,24) if 3*mass*closing[i-1]<cost<=3*mass*closing[i]]
    z_hits=[i for i in range(21,24) if 36*closing[i-1]<total<=36*closing[i]]
    w_start=first(21,lambda i:3*mass*closing[i]>=cost)
    z_start=first(21,lambda i:36*closing[i]>=total)
    def touch(start,level,den):
        if start<0:
            return -1,-1,False
        # The confirmation high has no intrabar ordering relative to its close.
        return (first(start+1,lambda i:peaks[i]*den>=level),
                first(start,lambda i:closing[i]*den>=level),
                any(peaks[i]*den>=level for i in range(12,start)))
    ah,ac,ap=touch(k,mid,2)
    bh,bc,bp=touch(w_start,u,1)
    out.update(state="READY",Q=q,LO=lo,HA=ha,HI=hi,ZB=zb,HB=hb,BOX=box,HC=hc,A=ha,B=hb,C=hc,
               k=k,below=below,middle=middle,first_w=w_start,first_z=z_start,a_high=ah,a_close=ac,
               b_high=bh,b_close=bc,a_before=ap,b_before=bp,jump=k>=0 and closing[k]>=u,late=k==23,
               both_internal=inside,quarter=(end-f)*4//(u-f) if f<=end<u else -1,
               cross_w=sum(1<<i for i in w_hits),cross_z=sum(1<<i for i in z_hits),
               L=str(Fraction(lower,4*scale)),M=str(Fraction(mid,2*scale)),
               W=str(Fraction(cost,3*mass*scale)),Z=str(Fraction(total,36*scale)),
               distance=str(Fraction(end-f,u-f)))
    return out


def margin(target,price):
    """Sign of ln(target / price) - 0.001 from rational bounds on exp(0.001)."""
    ratio=Fraction(target)/Fraction(price)
    require(ratio>0 and price>0,"price")
    if ratio<=1:
        return -1
    term=bound=Fraction(1)
    n=0
    while True:
        n+=1
        term/=1000*n
        bound+=term
        if ratio<=bound:
            return -1
        if ratio>=bound+term/(1000*(n+1)-1):
            return 1
