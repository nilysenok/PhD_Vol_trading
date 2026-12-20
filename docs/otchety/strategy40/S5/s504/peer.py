"""Role two. Integer price lattice, total variation and ordered return spacings."""
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
import math
import sys
from conditional.schedule05 import Decision
from r05_adapter import require, PAPERS
from s504.schema import Result, Snapshot, DAY, valid, verify


def possible(low,h,m):
    """Work from the largest quote strictly below the open upper bound."""
    if h<=0:
        return False
    top=Fraction(repr(sys.float_info.max))
    scaled=m*(low+h)
    r=sys.float_info.max if scaled>=top else float(scaled)
    if Fraction(repr(r))>=scaled:
        r=math.nextafter(r,0.)
    successor=math.nextafter(r,math.inf)
    floor=Fraction(repr(r))
    require(floor<scaled and (math.isinf(successor) or scaled<=Fraction(repr(successor))),
            'upper bracket')
    return floor>m*low


def dispersion(rows,p):
    def present(k):
        return {s for s,prices in rows.items() if s!=p and k in prices and prices[k].volume>0}
    left,pivot,end=map(present,(1,8,15))
    common=left&pivot&end
    complete=common.copy()
    for k in range(2,15):
        complete&=present(k)
    n=len(common)
    def bits(group):
        return sum(2**PAPERS.index(s) for s in group)
    def distribution(i,j):
        ratios=sorted(rows[s][j].close/rows[s][i].close for s in common)
        total=sum(((2*i+1-n)*r for i,r in enumerate(ratios)),Fraction())
        ties=sum(k*(k-1)//2 for k in Counter(ratios).values())
        return total,ties,ratios.count(1)
    first,eq1,z1=distribution(1,8)
    second,eq2,z2=distribution(8,15)
    denominator=max(1,n*(n-1)//2)
    spread=0
    if n>=12 and min(first,second)>0:
        spread=2 if 1000*second>denominator else 1
    return dict(m1=bits(left),m8=bits(pivot),m15=bits(end),mask=bits(common),continuous=bits(complete),
                n=n,g1=float(first*10000/denominator),g2=float(second*10000/denominator),
                same1=eq1,same2=eq2,flat1=z1,flat2=z2,spread=spread,
                shrink=(first>second)-(first<second))


def compute(rows,p,t,lag,m,shadow):
    source=rows[p]
    scale=math.lcm(*(x.denominator for b in source.values() for x in (b.high,b.low,b.close)))
    def units(v):
        return v.numerator*(scale//v.denominator)
    c={i:units(b.close) for i,b in source.items()}
    hi={i:units(b.high) for i,b in source.items()}
    lo={i:units(b.low) for i,b in source.items()}
    def half(end):
        times=range(end,end-7,-1)
        path=[c[i]-c[i-1] for i in times]
        length=sum(map(abs,path))
        change=c[end]-c[end-7]
        plus=(length+change)//2
        return (length,change,plus,length-plus,sum(x>0 for x in path),sum(x<0 for x in path),
                max(hi[i] for i in times),min(lo[i] for i in times))
    v1,r1,p1,n1,u1,d1,h1,l1=half(8)
    v2,r2,p2,n2,u2,d2,h2,l2=half(15)
    length=v1+v2
    er=Fraction(c[15]-c[1],length) if length else Fraction()
    e=0 if not length else 1 if c[15]<=c[1] else 2 if 10*(c[15]-c[1])<3*length else 3
    total=sum(max(hi[k]-lo[k],abs(hi[k]-c[k-1]),abs(lo[k]-c[k-1])) for k in range(15,1,-1))
    u=max(h1,h2)
    den=14*u
    bp=10000*total
    band=0 if bp<10*den else bisect_left([15*den,20*den,30*den],bp)+1
    gap=10000*(c[16]-u)
    depth=bisect_left([25*u,50*u,100*u],gap)+1
    shift=h2-h1
    bottom=l2-l1
    high=h2>h1>l1
    grid='NA'
    if high:
        grid='SHADOW' if shadow else 'OPEN' if possible(Fraction(l1,scale),Fraction(shift,scale),m) else 'EMPTY'
    spin=dispersion(rows,p)
    def cmp(a,b):
        return 1 if a>b else -1 if a<b else 0
    f=Snapshot(t=t,zero=sum(2**(k-1) for k,b in source.items() if b.volume==0),
               u=u/scale,close=c[16]/scale,d=gap/u,depth=depth,atr=total/(14*scale),
               a=bp/den,band=band,er=float(er),efficiency=e,
               p1=p1/scale,n1=n1/scale,p2=p2/scale,n2=n2/scale,
               up1=u1,down1=d1,up2=u2,down2=d2,impulse=cmp(p2,p1),
               easing=cmp(n1,n2),acceleration=cmp(r2,r1),
               w1=(h1-l1)/scale,w2=(h2-l2)/scale,h=shift/scale,l=bottom/scale,
               higher=high,lift=cmp(l2,l1),wider=cmp(shift,bottom),grid=grid,**spin)
    def denial(k):
        if k=='Q':
            return ''
        if total*1000<den:
            return 'LOW_ATR'
        if k=='T':
            return ''
        if k[0]=='A':
            if spin['n']<=11:
                return 'PANEL'
            return 'NO_SHRINK' if k=='A' and spin['shrink']!=1 else ''
        if k[0]=='B':
            if min(u1,d1)==0:
                return 'NO_SWING'
            if k=='BA' and c[15]+c[1]<=2*c[8]:
                return 'NO_ACCEL'
            if k in ('BI','B') and v2+r2<v1+r1:
                return 'WEAKER_UP'
            if k in ('BN','B') and v2-r2>=v1-r1:
                return 'NO_EASING'
            return ''
        if h1==l1:
            return 'FLAT_FIRST'
        if h1>=h2:
            return 'NO_HIGH'
        if k in ('CX','C') and bottom>=shift:
            return 'NO_WIDEN'
        return 'NO_LIFT' if k in ('CL','C') and bottom<=0 else ''
    result={}
    for k in DAY:
        why=denial(k)
        result[k]=Decision(why,t,t) if why else Decision('ELIGIBLE',t,t,t+lag)
    return f,result


def scan(bars,day,lag=2,shadow=False):
    valid(bars,day,lag)
    panels=[{p:{} for p in PAPERS} for _ in range(2)]
    for b in bars:
        n,i=divmod((b.time.hour-10)*6+b.time.minute//10,16)
        if n<2:
            panels[n][b.ticker][i+1]=b
    out={}
    for p in PAPERS:
        flags=[]
        for panel in panels:
            rows=panel[p]
            if len(rows)<16:
                flags.append('MISSING')
            elif any(rows[k].high>=rows[16].close for k in range(15,1,-1)):
                flags.append('NO_BREAK')
            else:
                flags.append('Q')
        if 'Q' in flags:
            i=flags.index('Q')
            m=100 if p=='IRAO' and day.isoformat()>='2015-01-20' else 1
            f,dec=compute(panels[i],p,(i+1)*16,lag,m,shadow)
        else:
            f,dec=Snapshot(),{k:Decision('NO_EVENT') for k in DAY}
        out[p]=Result(f,dec,tuple(flags))
        verify(out[p],lag,p)
    return out
