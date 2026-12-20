"""S5-06 v1. One observed opening, one decision. Only closed data in each row."""
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache
import math

from candidate.projection import rational, coefficient, FIELDS
from r05_adapter import PAPERS, require

DAY=('Q','TA','AH','GA','A','TB','BY','GB','B','TC','GC','C')
NAMES=('REF118','E_REF',*DAY,*('E_'+k for k in DAY))
CHANGE=date(2015,1,20)
REASONS='calendar own_e own_f core_e core_f prior opening prefix local ban'.split()


@dataclass(frozen=True)
class Snapshot:
    e: str=''
    f: str=''
    own_e: str=''
    own_f: str=''
    core_e: int=0
    core_f: int=0
    full_e: int=0
    full_f: int=0
    last_e: int=-1
    last_f: int=-1
    zeros_e: int=0
    zeros_f: int=0
    prev_close: float=0.
    l: float=0.
    p: float=0.
    u: float=0.
    h: float=0.
    w: float=0.
    open_time: int=-1
    o: float=0.
    open1: float=0.
    current: int=0
    zero: int=0
    ban: bool=False
    missing: int=0
    c1: float=0.
    c6: float=0.
    c10: float=0.
    c11: float=0.
    c12: float=0.
    v: float=0.
    local_low: float=0.
    z: float=0.
    low10: float=0.
    high10: float=0.
    low_z: float=0.
    high_z: float=0.
    gap: float=0.
    depth: float=0.
    min_gap: float=0.
    end_gap: float=0.
    g: int=0
    d: int=0
    above: int=0
    crossings: int=0
    first: int=0
    prior_u: int=0
    ol: int=0
    op: int=0
    ou: int=0
    ow: int=0
    hu: int=0
    lp: int=0
    pu: int=0
    one: int=0
    six: int=0
    ten: int=0
    gates11: int=0
    gates12: int=0
    local_free: int=0
    local_fixed: int=0
    forced: int=0
    can_a: bool=False
    can_l: bool=False
    can_h: bool=False
    can_j: bool=False

    @property
    def early(self):
        return 0<=self.open_time<36000

    @property
    def recovery(self):
        return self.one<=0<self.six


@dataclass(frozen=True)
class Signal:
    f: Snapshot
    decisions: tuple


def verify(signal):
    f=signal.f
    require(0<=f.missing<1<<len(REASONS) and f.ban==bool(f.missing&512),'rejection mask')
    if f.missing:
        require(not signal.decisions,'premature signal')
        return
    require(f.own_e==f.e and f.own_f==f.f and f.f<f.e and f.core_e==f.core_f==47
            and f.current==4095 and 0<=f.open_time<=36000 and f.g in (1,2,3),'readiness')
    require(f.first==next((k for k in range(2,7) if f.crossings&(1<<k)),0)
            and (not f.recovery or f.first>0),'return crossing')
    q,w,p,u=[bool(f.gates11&f.gates12&v) for v in (1,2,4,8)]
    require(q==(1<=f.d<=3) and not f.local_free&f.forced and not f.local_fixed&~f.local_free,
            'reachability')
    ta=q and w
    tb=q and p
    tc=q and u and f.ten<=0
    want=(q,ta,ta and f.ou>0,f.ow>0,ta and f.ow>0,tb,tb and f.op<0,f.op<0,
          tb and f.op<0 and f.recovery,tc,f.ol>0>f.ou,tc and f.ol>0>f.ou)
    require(tuple(k for k,y in zip(DAY,want) if y)==signal.decisions,'permissions')


def scale(p,d):
    return 100 if p=='IRAO' and d>=CHANGE else 1


class Feed:
    """One role only. Never infer the calendar from normalized or forward-filled data."""
    def __init__(self,panel):
        self.panel=panel
        convert=rational if panel.role=='author' else coefficient
        self.bars={p:len(panel.sources[p]['vremya']) for p in PAPERS}
        self.unit={p:0 for p in PAPERS}
        @lru_cache(maxsize=131072)
        def price(p,day,v):
            from datetime import datetime
            return convert(p,datetime.combine(day,datetime.min.time()),v)
        self.price=price
        for p in PAPERS:
            src=panel.sources[p]
            for i,t in enumerate(src['vremya']):
                day=t.date()
                for field in FIELDS:
                    z=float(panel.markets[p][field][i])
                    x=float(price(p,day,float(src[field][i])))
                    if z!=x:
                        require(abs(z-x)<=math.ulp(z),'C105 conversion')
                        self.unit[p]+=1

    def read(self,p,shadow):
        raw=self.panel.sources[p]
        converted=self.panel.markets[p]
        def get(key,index):
            if shadow:
                return Fraction(float(converted[key][index]))
            return self.price(p,raw['vremya'][index].date(),float(raw[key][index]))
        return get
