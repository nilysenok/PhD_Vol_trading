"""Balanced comparisons of actual control purchases, overlapping strata evaluated separately."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from fractions import Fraction as Q
import math

from capital05_money import WEIGHT
from r05_adapter import PAPERS,TRADE,END,require


MANDATORY=('A_T','A_H','A_G','B_Y','B_F','B_T','B_G','C_T','C_L','C_H','C_G')
LABELS=MANDATORY+('A_HG','A_Q','B_Q','B_E','B_S','C_LG','C_HG','C_Q','C_J')
CONTROLS=dict(A=('Q','TA','AH','GA'),B=('Q','TB','BY','GB'),C=('Q','TC','GC'))
MONEY=tuple((pre+k,pre+c) for pre in ('','E_') for k,v in CONTROLS.items()
            for c in v)+tuple(('E_'+k,'E_REF') for k in 'ABC')
WIDE=tuple((pre+k,pre+v) for pre in ('','E_') for k,v in [('TA','Q'),('AH','TA'),
            ('TB','Q'),('BY','TB'),('TC','Q'),('A','B'),('A','C'),('B','C')])
require(len(set(LABELS))==20 and len(set(MONEY))==25 and len(set(WIDE))==16
        and not set(WIDE)&set(MONEY),'contrast inventory')


@dataclass(frozen=True)
class Case:
    day: date
    p: str
    early: bool
    g: int
    d: int
    group: int
    money: float
    fresh: float
    exact: Q

    @property
    def cell(self):
        return self.p,self.early,self.g,self.d


def memberships(signal):
    """Eligibility is evaluated before matching and before adjusting for slot conflicts."""
    f=signal.f
    books=signal.decisions
    if f.missing:
        return
    above=f.gates11&f.gates12
    low=f.lp<0 and f.op<0 and f.ol!=0
    high=f.pu<0 and f.op>0 and f.ou!=0
    choices=[
        ('A_T','TA',True,False,True), ('A_H','AH',f.hu>0,False,True),
        ('A_G','GA',True,True,False),
        ('B_Y','BY',True,True,True), ('B_F','BY',f.one<=0,True,True),
        ('B_T','TB',f.recovery,True,True), ('B_G','GB',True,True,False),
        ('C_T','TC',f.ol!=0 and f.ou!=0,False,True),
        ('C_L','TC',low,False,True), ('C_H','TC',high,False,True),
        ('C_G','GC',True,True,False),
        ('A_HG','AH',f.hu>0 and f.can_a,True,True),
        ('A_Q','GA',above&2 and f.local_free&1,True,False),
        ('B_Q','GB',f.recovery and above&4 and f.local_free&2,True,False),
        ('B_E','BY',f.six>0,True,True), ('B_S','TB',f.recovery and f.op!=0,True,True),
        ('C_LG','TC',low and f.can_l,True,True), ('C_HG','TC',high and f.can_h,True,True),
        ('C_Q','GC',f.ten<=0 and above&8 and f.local_free&4,True,False),
        ('C_J','Q','GC' in books and above&8 and f.local_free&4 and f.can_j,True,True)]
    for name,c,ok,g,d in choices:
        if c in books and ok:
            require(not d or f.d>0,'missing breakout depth')
            yield name,c,f.g if g else 0,f.d if d else 0,int(name[0] in books)

def count(rows):
    return dict(n=len(rows),dates=len({q.day for q in rows}),tickers=len({q.p for q in rows}))


def exact_rows(rows,n):
    """Second evaluation. Count composition before adding each exact integer quotient."""
    counts=defaultdict(lambda:[0]*n)
    for r in rows:
        counts[(r.early,r.day.year<=2018,r.p,r.g,r.d)][r.group]+=1
    mass=sum(min(v) for v in counts.values())
    sums=[[[0,1] for _ in range(3)] for i in range(n)]
    x,y=WEIGHT.as_integer_ratio()
    for r in rows:
        size=counts[(r.early,r.day.year<=2018,r.p,r.g,r.d)]
        minimum=min(size)
        if minimum:
            for z,amount in zip(sums[r.group],(r.money,r.fresh,r.exact)):
                a,b=amount.as_integer_ratio()
                a*=minimum*y
                b*=size[r.group]*mass*x
                g=math.gcd(b,z[1])
                z[0]=z[0]*(b//g)+a*(z[1]//g)
                z[1]*=b//g
                common=math.gcd(*z)
                z[0]//=common
                z[1]//=common
    return mass,sums


def matched(label,rows):
    require(label in LABELS,'label')
    n=2
    require(len({q.day.year<=2018 for q in rows})<=1 and
            len(set((q.p,q.day) for q in rows))==len(rows),'mixed parts or duplicate')
    cells=defaultdict(lambda:[[] for i in range(n)])
    for r in rows:
        require(r.group in range(n) and type(r.early) is bool and r.p in PAPERS and
                TRADE.date()<=r.day<=END.date() and r.day.weekday()<5 and
                r.g in range(4) and r.d in range(4) and (r.g or r.d)
                and isinstance(r.exact,Q) and type(r.money) is type(r.fresh) is float
                and math.isfinite(r.money) and math.isfinite(r.fresh),'case domain')
        cells[r.cell][r.group].append(r)
    groups=[g for g in cells.values() if all(g)]
    before=[count([r for r in rows if r.group==i]) for i in range(n)]
    after=[count([r for g in groups for r in g[i]]) for i in range(n)]
    w=sum(min(map(len,g)) for g in groups)
    ok=all(b['dates']>=20 and b['tickers']>=5 for b in after)
    result=dict(raw=before,matched=after,weight=w,cells=len(cells),common=len(groups),
                status='SUPPORTED' if ok else 'INSUFFICIENT')
    mass,check=exact_rows(rows,n)
    require(mass==w,'mass')
    if not w:
        return dict(result,values=None,deltas=None)
    values=[[Q() for _ in range(3)] for i in range(n)]
    for g in groups:
        weight=min(map(len,g))
        for i,side in enumerate(g):
            coeff=Q(weight,w*len(side))/Q(WEIGHT)
            for k,attr in enumerate(('money','fresh','exact')):
                values[i][k]+=coeff*sum(Q(getattr(v,attr)) for v in side)
    for v,z in zip(values,check):
        for amount,parts in zip(v,z):
            require([amount.numerator,amount.denominator]==parts,'exact average')
    vectors=[(-1,1)]
    deltas=[]
    for vector in vectors:
        diffs=[sum(c*v for c,v in zip(vector,column)) for column in zip(*values)]
        signs=[(v>0)-(v<0) for v in diffs]
        deltas.append(dict(ratios=[[str(v.numerator),str(v.denominator)] for v in diffs],
                           signs=signs,agreement=len(set(signs))==1))
    return dict(result,values=[[str(x) for x in v] for v in values],deltas=deltas)


def folds(rows,part):
    years=range(2015,2019) if part==1 else range(2019,2022)
    require(part in (1,2) and all(q.day.year in years for q in rows),'wrong part')
    for y in years:
        yield str(y),[r for r in rows if r.day.year!=y]
    for p in PAPERS:
        yield p,[r for r in rows if r.p!=p]
