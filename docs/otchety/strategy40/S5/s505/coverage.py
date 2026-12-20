"""Frozen definitions. Exact means on the bought controls, including balanced four-cell effects."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from fractions import Fraction as Q
import math
from capital05_money import WEIGHT
from r05_adapter import PAPERS,TRADE,END,require
from s505.schema import SLOTS


BINARY=('A','B','A_O','B_O','C_M','C_L','C_RX','C_RY','C_DX','C_DY',
        'A_V','B_V','C_RX0','C_RY0','C_DX0','C_DY0','C_IN_R','C_IN_D','C_XM','C_YM')
FOUR=('C_XX','C_YY')
LABELS=BINARY+FOUR
MANDATORY=BINARY[:10]
CONTROLS=dict(A=('N','MA','OA','M'),B=('N','MB','OB','M'),C=('N','M','L','CP','CH'))
MONEY=tuple((pre+k,pre+c) for pre in ('','E_') for k,v in CONTROLS.items()
            for c in v)+tuple(('E_'+k,'E_REF') for k in 'ABC')
WIDE=tuple((pre+k,pre+'N') for pre in ('','E_') for k in ('M','MA','MB','OA','OB','L','CP','CH'))
require(len(set(LABELS))==22 and len(set(MONEY))==29 and len(set(WIDE))==16
        and not set(WIDE)&set(MONEY),'contrast inventory')


@dataclass(frozen=True)
class Case:
    day: date
    p: str
    t: int
    state: str
    depth: int
    band: int
    group: int
    money: float
    fresh: float
    exact: Q

    @property
    def cell(self):
        return self.p,self.t,self.state,self.depth,self.band


def memberships(f,state):
    """For a mechanically bought retry, yield (label, bought control, cell detail, side)."""
    require(state in ('X','Y') and not f.missing and f.t in SLOTS,'first state')
    a=state=='X'
    k,m=('A','MA') if a else ('B','MB')
    yield k,m,0,int(f.local)
    if f.old!=f.local:
        yield k+'_O',m,0,int(f.local)
    if f.grid_v:
        yield k+'_V',m,f.band,int(f.local)
    dip=int(bool(f.dips))
    record=int(f.record)
    yes=dip*record
    yield 'C_M','M',0,yes
    yield 'C_'+state+'M','M',0,yes
    if f.local:
        yield 'C_L','L',0,yes
        if dip:
            yield 'C_R'+state+'0','CP',0,record
    if record:
        yield 'C_D'+state+'0','CH',0,dip
    if not f.grid_w:
        return
    require(f.local and f.old and f.band>0,'W eligibility')
    inside=not a and bool(f.dips&60) and not f.dips&3
    if dip:
        yield 'C_R'+state,'CP',f.band,record
        if inside:
            yield 'C_IN_R','CP',f.band,record
    if record:
        yield 'C_D'+state,'CH',f.band,dip
        if not a and (inside or not dip):
            yield 'C_IN_D','CH',f.band,dip
    yield 'C_'+state*2,'M',f.band,dip+2*record


def count(rows):
    return dict(n=len(rows),dates=len({q.day for q in rows}),tickers=len({q.p for q in rows}))


def exact_rows(rows,n):
    """Second evaluation. Count composition before adding each exact integer quotient."""
    counts=defaultdict(lambda:[0]*n)
    for r in rows:
        counts[(r.state,r.day.year<=2018,r.t,r.p,r.depth,r.band)][r.group]+=1
    mass=sum(min(v) for v in counts.values())
    sums=[[[0,1] for _ in range(3)] for i in range(n)]
    x,y=WEIGHT.as_integer_ratio()
    for r in rows:
        size=counts[(r.state,r.day.year<=2018,r.t,r.p,r.depth,r.band)]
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
    n=4 if label in FOUR else 2
    require(len({q.day.year<=2018 for q in rows})<=1 and
            len(set((q.p,q.day) for q in rows))==len(rows),'mixed parts or duplicate')
    cells=defaultdict(lambda:[[] for i in range(n)])
    for r in rows:
        require(r.group in range(n) and r.state in ('X','Y') and r.p in PAPERS and
                TRADE.date()<=r.day<=END.date() and r.day.weekday()<5 and
                r.t in SLOTS and r.depth in (1,2,3,4) and r.band in range(-4,5)
                and isinstance(r.exact,Q) and type(r.money) is type(r.fresh) is float
                and math.isfinite(r.money) and math.isfinite(r.fresh),'case domain')
        if n==4:
            require(label[-1]==r.state,'state')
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
    vectors=[(-1,1)] if n==2 else [(0,-1,0,1),(0,0,-1,1),(-1,0,0,1),(1,-1,-1,1)]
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
