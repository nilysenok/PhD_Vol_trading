"""Contract S5-07 v1. Observations end at the close of core address 6."""
from dataclasses import dataclass
from datetime import date
from fractions import Fraction as Q
from typing import NamedTuple

from r05_adapter import require

DAY=('Q','A','B','C','AJ','BY','AR','BR','CR','A2','B2','C2')
NAMES=('REF118','E_REF',*DAY,*('E_'+s for s in DAY))
HEIGHTS=('U','W','T','M','WR','TR','MR','J','P')
# Each bit is a reason. The last bit can suppress an otherwise known price event.
REASONS='past own_e own_f core_e core_f flat_e week month coverage first six ban'.split()
BAN=1<<11


class Range(NamedTuple):
    """First and last global FULL row numbers refer to the current ticker."""
    high: Q
    low: Q
    close: Q
    hi0: int
    hi1: int
    lo0: int
    lo1: int
    end: int

    @property
    def pivot(self):
        return (self.high+self.low+self.close)/3


class Window(NamedTuple):
    dates: tuple
    cores: tuple
    prices: object  # Range or None for an incomplete calendar

    @property
    def complete(self):
        return bool(self.dates) and all(n==47 for n in self.cores)


class Touch(NamedTuple):
    above: int  # six bits, bit 0 for core address 1
    low: int
    high: int
    j: int      # zero if no close above, 1..6 otherwise
    first_run: int
    last_run: int
    repeated: int
    opened: int  # sign of O_1 minus H
    native: int  # sign of O minus H
    earlier: tuple  # signs of pre-core closes
    q: bool


@dataclass(frozen=True)
class Snapshot:
    previous: tuple     # latest two common sessions, newest first
    own: tuple          # latest two own FULL dates, including weekends
    prior: tuple        # bounds e,f or None
    cores: tuple        # size of e and f cores
    windows: tuple      # W, M, W', M'
    prefix: int         # bit mask addresses 1..6
    zero: int
    first_time: int     # microseconds after midnight, -1 if unavailable
    opening: tuple      # O, O1 if present, otherwise None
    pre: tuple          # pre-core closes
    closes: tuple       # six entries including missing
    missing: int
    levels: tuple=()
    touches: tuple=()
    old: tuple=()       # old W,T,M and event or pairs of None

    @property
    def early(self):
        return 0<=self.first_time<36000_000000

    @property
    def complete(self):
        return all(w.complete for w in self.windows)

    def visit(self,k):
        return self.touches[HEIGHTS.index(k)]

    def level(self,k):
        return self.levels[HEIGHTS.index(k)]


@dataclass(frozen=True)
class Signal:
    f: Snapshot
    # Rights before and after the submission ban. Slot and execution are checked later.
    flags: tuple=()
    decisions: tuple=()


def verify(s):
    f=s.f
    require(0<=f.missing<1<<len(REASONS) and len(f.windows)==4 and
            0<=f.zero<=f.prefix<=63 and not f.zero&~f.prefix and len(f.closes)==6,'schema')
    for w in f.windows:
        require(len(w.cores)==len(w.dates) and all(0<=x<=47 for x in w.cores) and
                tuple(sorted(set(w.dates)))==w.dates,'window key')
    if f.missing&~BAN:
        require(not any((s.flags,s.decisions,f.touches,f.levels,f.old)),'unavailable')
        return
    require(len(f.previous)==2 and f.own==f.previous and f.cores==(47,47) and
            f.prefix==63 and len(f.levels)==len(f.touches)==9 and
            len(f.old)==3 and all(w.prices for w in f.windows),'ready')
    e,h=f.prior
    w,m,r,z=[a.prices for a in f.windows]
    require(e.low<e.high and
            f.levels==(e.high,w.high,w.pivot,m.high,r.high,r.pivot,z.high,max(e.high,h.high),e.close),
            'height')
    for x,t in zip(f.levels,f.touches):
        a,b=f.opening
        require(0<=t.low<=t.above<=t.high<=63 and not t.low&~t.above and not t.above&~t.high,
                'OHLC')
        above=[k for k,c in enumerate(f.closes,1) if c>x]
        require(t.above==sum(1<<(i-1) for i in above) and t.j==next(iter(above),0) and
                t.opened==(b>x)-(b<x) and t.native==(a>x)-(a<x),'levels')
        require(t.q==(b<=x and bool(above) and above[0]+1 in above and 6 in above),'confirmation')
    u,W,T,M,WR,TR,MR,J,P=f.levels
    j=f.visit('U').j
    q=f.visit('U').q
    a=f.visit('W')
    def recovered(y):
        return q and j>2 and f.closes[0]<=y<max(f.closes[1:j-1])
    end=f.closes[-1]
    truth=(q,a.q,recovered(T),q and end>M,a.opened<=0 and 1<=a.j<=5,
           q and f.closes[0]<=T<u,f.visit('WR').q,recovered(TR),q and end>MR,
           f.visit('J').q,recovered(P),q and end>J)
    require(s.flags==tuple(k for k,y in zip(DAY,truth) if y) and
            s.decisions==(() if f.missing&BAN else s.flags),'permission')
    for c,r in (('A','AJ'),('B','BY'),('BY','Q'),('C','Q')):
        require(c not in s.flags or r in s.flags,'nesting')
    require(not (q and 'A2' in s.flags) or 'C2' in s.flags,'conditional nesting')
    require(len(f.windows[3].dates)<2 or 'CR' not in s.flags or 'C2' in s.flags,'month')
