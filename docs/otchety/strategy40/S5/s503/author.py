"""Scan consecutive windows. Each close updates one of five last-visit indices."""
from fractions import Fraction as Q
import math
import sys
from conditional.schedule05 import Decision, address
from r05_adapter import require, PAPERS
from s503.schema import Result, Snapshot, PAIRS, DAY, AT, valid, verify


def exists(low,high,m):
    """First representable positive decimal quote above the open lower end."""
    a,b=low*m,high*m
    if a>=b or a>=Q(str(sys.float_info.max)):
        return False
    x=float(a)
    if Q(str(x))<=a:
        x=math.nextafter(x,math.inf)
    if math.isinf(x):
        return False
    require(Q(str(math.nextafter(x,0.)))<=a<Q(str(x)),'lower bracket')
    return Q(str(x))<=b


def grid(u,top,depth,m,hit):
    a=u*Q((10000,10025,10050,10100)[depth-1],10000)
    cap=Q(str(sys.float_info.max))/m
    b=min(cap,u*Q((10025,10050,10100)[depth-1],10000)) if depth<4 else cap
    no=exists(a,min(top,b),m)
    yes=exists(max(a,top),b,m)
    require(yes if hit else no,'impossible record')
    if yes and no:
        return 'BOTH'
    if top<=u:
        return 'AUTO_U'
    if top<=a:
        return 'AUTO_BIN'
    if top>=b:
        return 'NEVER_BIN'
    return 'GRID_HIT' if yes else 'GRID_MISS'


def rules(f,lag):
    if not f.t:
        return dict.fromkeys(DAY,Decision('NO_EVENT'))
    last={}
    for i,x in enumerate(f.word,4):
        last[x]=i
    out={}
    def emit(k,failed=''):
        out[k]=Decision(failed or 'ELIGIBLE',f.t,f.t,0 if failed else f.t+lag)
    emit('Q')
    for k,(x,y) in PAIRS.items():
        state='' if x in last and y in last else 'NO_PAIR'
        if k=='C':
            emit('CQ',state)
            state=state or ('' if f.record else 'NO_RECORD')
        emit(k+'P',state)
        emit(k,state or ('REVERSE' if last[x]>last[y] else ''))
        emit(k+'R',state or ('FORWARD' if last[x]<last[y] else ''))
    return out


def evaluate(b,t,m,shadow):
    if None in b:
        return 'MISSING',None
    u=max(x.high for x in b[:3])
    f=min(x.low for x in b[:3])
    p=(f+u+b[2].close)/3
    if f==u:
        return 'FLAT',None
    if b[8].close<=p:
        return 'LOW',None
    if b[8].close>u:
        return 'ABOVE',None
    if b[9].close<=u:
        return 'NO_BREAK',None
    def state(c):
        return 'D' if c<f else 'L' if c<p else 'Z' if c==p else 'M' if c<=u else 'H'
    word=''.join(state(x.close) for x in b[3:8])
    zone=1 if b[8].close<=(p+u)/2 else 2
    dep=10000*(b[9].close/u-1)
    segment=1+sum(dep>q for q in (25,50,100))
    top=max(v.high for v in b[3:9])
    hit=b[9].close>top
    mark=grid(u,top,segment,m,hit) if 'D' in word and 'L' in word and not shadow else 'NA'
    zero=sum(1<<j for j,v in enumerate(b) if not v.volume)
    return 'Q',Snapshot(t,segment,zone,word,hit,mark,zero)


def scan(bars,day,lag=2,shadow=False):
    valid(bars,day,lag)
    tape={(b.ticker,b.time):b for b in bars}
    picked={}
    flags={p:[] for p in PAPERS}
    for t in range(10,41,10):
        clocks=[address(day,k) for k in range(t-9,t+1)]
        for p in PAPERS:
            w,f=evaluate([tape.get((p,i)) for i in clocks],t,100 if p=='IRAO' and day>=AT else 1,shadow)
            flags[p].append(w)
            if f and p not in picked:
                picked[p]=f,rules(f,lag)
    out={}
    for p in PAPERS:
        f,d=picked.get(p,(Snapshot(),rules(Snapshot(),lag)))
        out[p]=Result(f,d,tuple(flags[p]))
        verify(out[p],lag)
    return out
