"""S5-05. Prices at the two decision times, distinct from actual submissions."""
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from r05_adapter import require

SLOTS = tuple(range(5,11))
DAY = ('N','M','MA','OA','A','MB','OB','B','L','CP','CH','C')
NAMES = ('REF118','E_REF',*DAY,*('E_'+k for k in DAY))


@dataclass(frozen=True)
class Snapshot:
    t: int = 0
    missing: int = 0
    zero: int = 0
    bans: int = 0
    dips: int = 0
    phase: str = 'NO_EVENT'
    u: float = 0.
    f: float = 0.
    pivot: float = 0.
    q: float = 0.
    depth: int = 0
    initial: float = 0.
    v: float = 0.
    w: float = 0.
    z: float = 0.
    end: float = 0.
    local_depth: float = 0.
    band: int = 0
    old: bool = False
    local: bool = False
    record: bool = False
    grid_v: bool = False
    grid_w: bool = False
    low_v: float = 0.


@dataclass(frozen=True)
class Signal:
    f: Snapshot
    windows: tuple
    # Conditional permissions assuming the matching state. No execution information.
    x: tuple
    y: tuple

    def rule(self,name,state):
        require(name in DAY,'unknown book')
        return name in {'X':self.x,'Y':self.y,'':()}[state]


def verify(q):
    f=q.f
    require(len(q.windows)==6 and set(q.windows)<={'MISSING','FLAT','NO_BREAK','Q'} and
            f.t==next((k for k,v in zip(SLOTS,q.windows) if v=='Q'),0),'first signal')
    if not f.t:
        require(f==Snapshot() and q.x==q.y==(),'no signal')
        return
    require(f.depth in (1,2,3,4) and f.u>=f.f>0 and f.q>=f.u and f.phase in
            ('MISSING','CANCEL','CONFIRM') and (f.phase=='MISSING')==bool(f.missing&16)
            and 0<=f.dips<128 and 0<=f.bans<32768 and 0<=f.missing<32768
            and 0<=f.zero<32768 and not(f.missing&(f.bans|f.zero|15|(f.dips<<4)))
            and not (f.phase=='CONFIRM' and f.dips&1),'setup')
    if f.missing:
        require(not(q.x or q.y or f.record or f.local or f.old or f.grid_v or f.grid_w),'missing')
        return
    require(-4<=f.band<=4 and f.old==(f.band>0) and
            (not f.record or f.local and f.old) and
            (not f.grid_w or f.local and f.old),'event implications')
    for status,actual in [('X',q.x),('Y',q.y)]:
        expected={'M','MA' if status=='X' else 'MB'}
        if f.old:
            expected.add('OA' if status=='X' else 'OB')
        if f.local:
            expected.update(('L','A' if status=='X' else 'B'))
            if f.dips:
                expected.add('CP')
        if f.record:
            expected.add('CH')
            if f.dips:
                expected.add('C')
        require(actual==tuple(k for k in DAY if k in expected),'predicate inventory')


@dataclass(frozen=True)
class Intent:
    kind: str
    known: datetime
    target: datetime
    expires: datetime
    due: datetime
    confirm: Optional[datetime] = None


@dataclass
class Outcome:
    result: str
    entry: Optional[datetime] = None
    exit: Optional[datetime] = None
    activation: str = ''
    release: Optional[datetime] = None
    state: str = ''
    obstacles: str = ''
    accepted: bool = False
