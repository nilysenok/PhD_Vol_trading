"""Role two. Compare cross products and traverse past closes in reverse."""
from bisect import bisect_left
from fractions import Fraction
import math
import sys
from conditional.schedule05 import Decision
from r05_adapter import require, PAPERS
from s503.schema import Result, Snapshot, DAY, valid, verify


def possible(a,b,m):
    """Last attainable observation at or below b, in the unadjusted input units."""
    if b<=a:
        return False
    top=Fraction(repr(sys.float_info.max))
    scaled=m*b
    r=sys.float_info.max if scaled>=top else float(scaled)
    if Fraction(repr(r))>scaled:
        r=math.nextafter(r,0.)
    successor=math.nextafter(r,math.inf)
    floor=Fraction(repr(r))
    require(floor<=scaled and (math.isinf(successor) or scaled<Fraction(repr(successor))),
            'upper bracket')
    return floor>m*a


def feasible(u,h,q,m,observed):
    maximum=Fraction(repr(sys.float_info.max))/m
    stops=[min(maximum,u+u/n) for n in (400,200,100)]+[maximum]
    low=u if q==1 else stops[q-2]
    high=stops[q-1]
    result=(possible(low,min(h,high),m),possible(max(low,h),high,m))
    require(result[int(observed)],'infeasible close')
    if all(result):
        return 'BOTH'
    if result[0]:
        return 'NEVER_BIN' if high<=h else 'GRID_MISS'
    return 'GRID_HIT' if h>low else 'AUTO_BIN' if h>u else 'AUTO_U'


def label(f,lag):
    if f.t==0:
        return {k:Decision('NO_EVENT') for k in DAY}
    split={}
    for token,pair in [('A','ML'),('B','LH'),('C','LD')]:
        filtered=[v for v in reversed(f.word) if v in pair]
        split[token]=0 if len(set(filtered))!=2 else 1 if filtered[0]==pair[0] else -1
    choices={'Q'}
    if split['C']:
        choices.add('CQ')
    for k,v in split.items():
        if v and (k!='C' or f.record):
            choices.update([k+'P',k if v==1 else k+'R'])
    out={}
    for k in DAY:
        if k in choices:
            item=Decision('ELIGIBLE',f.t,f.t,f.t+lag)
        elif not split[k[0]]:
            item=Decision('NO_PAIR',f.t,f.t)
        elif k.startswith('C') and not f.record:
            item=Decision('NO_RECORD',f.t,f.t)
        else:
            item=Decision('FORWARD' if len(k)==2 else 'REVERSE',f.t,f.t)
        out[k]=item
    return out


def window(rows,n,m,shadow):
    if set(rows)!=set(range(1,11)):
        return 'MISSING',None
    low=min(rows[i].low for i in [3,2,1])
    high=max(rows[i].high for i in [3,2,1])
    centre3=low+high+rows[3].close
    a,b=rows[9].close,rows[10].close
    if high<=low:
        return 'FLAT',None
    if a*3<=centre3 or a>high:
        return ('ABOVE' if a>high else 'LOW'),None
    if high>=b:
        return 'NO_BREAK',None
    zone=2 if 6*a>centre3+3*high else 1
    depth=bisect_left([25*high,50*high,100*high],10000*(b-high))+1
    cells=[]
    for i in (4,5,6,7,8):
        v=rows[i].close
        cells.append('H' if v>high else 'M' if 3*v>centre3 else 'Z' if 3*v==centre3
                     else 'L' if v>=low else 'D')
    threshold=max(rows[i].high for i in range(9,3,-1))
    above=all(b>rows[i].high for i in range(4,10))
    grid='NA'
    if not shadow and {'D','L'}<=set(cells):
        grid=feasible(high,threshold,depth,m,above)
    bits=0
    for j in reversed(range(1,11)):
        bits=bits*2+int(rows[j].volume==0)
    return 'Q',Snapshot(n*10,depth,zone,''.join(cells),above,grid,bits)


def scan(bars,day,lag=2,shadow=False):
    valid(bars,day,lag)
    by_symbol={p:[{} for _ in range(4)] for p in PAPERS}
    for b in bars:
        n,i=divmod((b.time.hour-10)*6+b.time.minute//10,10)
        if n<4:
            by_symbol[b.ticker][n][i+1]=b
    out={}
    for p,w in by_symbol.items():
        coef=100 if p=='IRAO' and day.isoformat()>='2015-01-20' else 1
        windows=[window(rows,k,coef,shadow) for k,rows in enumerate(w,1)]
        chosen=next((v for code,v in windows if code=='Q'),Snapshot())
        out[p]=Result(chosen,label(chosen,lag),tuple(k for k,_ in windows))
        verify(out[p],lag)
    return out
