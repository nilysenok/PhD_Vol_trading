"""Common evidence format and invariants for the amplitude experiment."""
from dataclasses import dataclass
from datetime import date

from conditional.schedule05 import Decision
from r05_adapter import PAPERS, require
from s503.schema import valid

DAY = ('Q','T','AT','A','BA','BI','BN','B','CH','CX','CL','C')
NAMES = ('REF118','E_REF',*DAY,*('E_'+k for k in DAY))
SLOTS = (16,32)
SPLIT = date(2015,1,20)


@dataclass(frozen=True)
class Snapshot:
    t: int = 0
    zero: int = 0
    u: float = 0.
    close: float = 0.
    d: float = 0.
    depth: int = 0
    atr: float = 0.
    a: float = 0.
    band: int = 0       # 0 below 10, 1..4 with upper ends 15,20,30,inf
    er: float = 0.
    efficiency: int = 0 # 0 undefined, 1 nonpositive, 2 below 0.3, 3 otherwise
    m1: int = 0
    m8: int = 0
    m15: int = 0
    mask: int = 0
    continuous: int = 0
    n: int = 0
    g1: float = 0.
    g2: float = 0.
    same1: int = 0
    same2: int = 0
    flat1: int = 0
    flat2: int = 0
    spread: int = 0    # 0 no common comparison, 1 <=10 bp, 2 >10 bp
    shrink: int = 0    # sign of G1-G2
    p1: float = 0.
    n1: float = 0.
    p2: float = 0.
    n2: float = 0.
    up1: int = 0
    down1: int = 0
    up2: int = 0
    down2: int = 0
    impulse: int = 0
    easing: int = 0
    acceleration: int = 0
    w1: float = 0.
    w2: float = 0.
    h: float = 0.
    l: float = 0.
    higher: bool = False
    lift: int = 0
    wider: int = 0
    grid: str = 'NA'


@dataclass(frozen=True)
class Result:
    facts: Snapshot
    decisions: dict
    windows: tuple


def verify(item,lag,paper):
    f=item.facts
    require(len(item.windows)==2 and set(item.windows)<={'MISSING','Q','NO_BREAK'}
            and set(item.decisions)==set(DAY),'day inventory')
    require(f.t==next((t for t,w in zip(SLOTS,item.windows) if w=='Q'),0),'first Q')
    if not f.t:
        require(f==Snapshot() and set(item.decisions.values())=={Decision('NO_EVENT')},'no Q')
        return
    require(f.depth in range(1,5) and f.efficiency in range(4) and f.band in range(5)
            and 0<=f.zero<65536 and 0<f.u<=f.close and f.atr>=0,'facts')
    union=f.m1|f.m8|f.m15
    require(0<=union<1<<17 and not union&(1<<PAPERS.index(paper)) and
            f.mask==f.m1&f.m8&f.m15 and f.continuous&f.mask==f.continuous
            and f.n==bin(f.mask).count('1'),'common set')
    pairs=f.n*(f.n-1)//2
    require(0<=min(f.same1,f.same2)<=max(f.same1,f.same2)<=pairs and
            0<=min(f.flat1,f.flat2)<=max(f.flat1,f.flat2)<=f.n and
            bool(f.spread)==(f.n>=12 and max(f.same1,f.same2)<pairs),'spread')
    require(min(f.up1,f.up2,f.down1,f.down2)>=0 and
            max(f.up1+f.down1,f.up2+f.down2)<=7,'step counts')
    yes={k for k,q in item.decisions.items() if q.status=='ELIGIBLE'}
    expect={'Q'}
    if f.band:
        expect.add('T')
        if f.n>=12:
            expect.add('AT')
            if f.shrink>0:
                expect.add('A')
        if f.up1 and f.down1:
            if f.impulse>=0:
                expect.add('BI')
            if f.easing>0:
                expect.add('BN')
            if f.acceleration>0:
                expect.add('BA')
            if {'BI','BN'}<=expect:
                require('BA' in expect,'B without BA')
                expect.add('B')
        if f.higher:
            expect.add('CH')
            if f.lift>0:
                expect.add('CL')
            if f.wider>0:
                expect.add('CX')
            if {'CX','CL'}<=expect:
                require(f.grid in ('OPEN','SHADOW'),'unattainable C')
                expect.add('C')
    require(yes==expect and f.grid in (('OPEN','EMPTY','SHADOW') if f.higher else ('NA',)),
            'rights or grid')
    require(all(v.probe==v.k==f.t and v.target==(f.t+lag if k in yes else 0)
                for k,v in item.decisions.items()),'destination')
