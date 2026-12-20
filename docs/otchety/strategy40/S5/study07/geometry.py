"""Cardinality and unit checks for S5-07. No file or strategy entry points."""
from dataclasses import dataclass
from fractions import Fraction as Q

from r05_adapter import PAPERS,require
from s507.schema import NAMES,DAY
from s507.coverage import MANDATORY,LABELS,MONEY,WIDE

TABLES=tuple(('scores clock slices hours ticker_year dd loss_pairs trades tail '
    'rights funds reserve delay opportunity units dividends '
    'windows barriers stages funnel path gap timing components '
    'risk moves differences composition intersections season maxT '
    'support exclusions shapes attrition complete cells margins exchange maxima targets').split())
PARTS=('R1','R2')
YEARS=dict(R1=tuple(range(2015,2019)),R2=(2019,2020,2021))
SETTINGS=('','E_')
FRONTS=(DAY,('E_REF',*('E_'+k for k in DAY)))
ALTERNATIVES=tuple((a,b) for group in FRONTS for a in group for b in group if a!=b)
DAYS=tuple(pre+k for pre in SETTINGS for k in DAY)
COMPARE=tuple((a,b,p) for a,b in MONEY+WIDE for p in (*PARTS,'R'))
BASES=tuple((pre,label,p) for pre in SETTINGS for label in LABELS for p in PARTS)
REMOVALS=tuple((*k,str(i)) for k in BASES for i in (*YEARS[k[-1]],*PAPERS))
BOUND=tuple((k,p,t) for k in DAYS for p in (*PARTS,'R') for t in ('entry','financial'))


def keys(items,expected):
    require(len(items)==len(set(items)) and set(items)==set(expected),'missing or duplicated keys')


def inventory():
    keys(NAMES,('REF118','E_REF',*DAYS))
    keys(TABLES,set(TABLES))
    require(len(TABLES)==41 and len(ALTERNATIVES)==288 and len(DAYS)==24 and
            len(set(BASES))==len(BASES)==80 and sum(k in MANDATORY for _,k,_ in BASES)==56
            and len(set(REMOVALS))==len(REMOVALS)==1640 and len(set(COMPARE))==len(COMPARE)==123
            and len(set(BOUND))==len(BOUND)==144,'study geometry')
    require(all(a in DAYS and b in NAMES[1:] and a.startswith('E_')==b.startswith('E_')
                for a,b,p in COMPARE),'incompatible books')
    return len(TABLES),len(ALTERNATIVES),len(COMPARE),len(BASES),len(REMOVALS),len(BOUND)


@dataclass(frozen=True)
class Book:
    buys:int
    load:Q
    gross:Q
    fee:Q
    rf:Q

    def __post_init__(self):
        require(type(self.buys) is int and self.buys>=0 and self.load>=0 and self.fee>=0,'denominator')

    @property
    def net(self):
        return self.gross-self.fee

    @property
    def x(self):
        return self.net-self.rf


def bridge(a,b):
    delta=a.net-b.net
    saved=b.fee-a.fee
    gross=a.gross-b.gross
    require(delta==gross+saved,'fee identity')
    freq=quality=ratio=net=x=None
    if a.buys and b.buys:
        ca,cb=Q(a.net)/a.buys,Q(b.net)/b.buys
        freq=(a.buys-b.buys)*(ca+cb)/2
        quality=(ca-cb)*(a.buys+b.buys)/2
        require(freq+quality==delta,'frequency identity')
    if delta:
        ratio=Q(saved)/delta
    if a.load and b.load:
        load=min(a.load,b.load)
        net=load*(Q(a.net)/a.load-Q(b.net)/b.load)
        x=load*(Q(a.x)/a.load-Q(b.x)/b.load)
    return dict(delta=delta,saved=saved,gross=gross,ratio=ratio,frequency=freq,
                quality=quality,same_net=net,same_x=x)
