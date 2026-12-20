"""Twenty overlapping labels on purchased bases. All returns refer to actual deposited campaigns."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from fractions import Fraction as Q
import math

from capital05_money import WEIGHT
from r05_adapter import PAPERS,TRADE,END,require

MANDATORY=tuple('A_J A_N A_F A_Q A_R A_2 B_Q B_T B_R B_2 C_Q C_F C_R C_2'.split())
LABELS=MANDATORY+tuple('A_L A_H B_I B_H C_L C_K'.split())
CONTROLS=dict(A=('AJ','Q','AR','A2'),B=('BY','Q','BR','B2'),C=('Q','CR','C2'))
MONEY=tuple((pre+k,pre+c) for pre in ('','E_') for k,v in CONTROLS.items()
            for c in v)+tuple(('E_'+k,'E_REF') for k in 'ABC')
WIDE=tuple((pre+k,pre+v) for pre in ('','E_') for k,v in [('AJ','Q'),('BY','Q'),
           ('AR','A2'),('BR','B2'),('CR','C2'),('A','B'),('A','C'),('B','C')])
require(len(set(LABELS))==20 and len(set(MONEY))==25 and len(set(WIDE))==16
        and not set(WIDE)&set(MONEY),'inventory')
FIELDS=('money','fresh','exact','gross','fee','rf')


@dataclass(frozen=True)
class Case:
    day: date
    p: str
    early: bool
    j: int
    length: int
    group: int
    complete: bool
    money: float
    fresh: float
    exact: Q
    gross: float
    fee: float
    rf: float

    @property
    def cell(self):
        return self.p,self.day.year,self.early,self.j,self.length


def memberships(signal):
    """Emit (label, bought basis, j of bought boundary, matched length, side).
    Buyer must still be checked for actual purchase and common feasibility.
    """
    s=signal.f
    books=signal.decisions
    if not books:
        return
    u,w,t,m,wr,tr,mr,h,p=s.levels
    a=s.visit('W').j
    j=s.visit('U').j
    z=s.closes
    o=s.opening[1]
    nw,nm=[len(k.dates) for k in s.windows[:2]]

    if 'AJ' in books:
        group=int('A' in books)
        yield 'A_J','AJ',a,0,group
        if a<=4 and z[-1]>w:
            yield 'A_N','AJ',a,0,int(z[a]>w)
        if a<=4 and z[a]>w:
            yield 'A_F','AJ',a,0,int(z[-1]>w)

    def versus(label,other,allowed,idx,length=0):
        current=label[0]
        if allowed and (current in books)!=(other in books):
            side=int(current in books)
            yield label,current if side else other,idx[side],length,side

    if w!=u and o<=min(w,u):
        yield from versus('A_Q','Q',True,(j,a))
        yield from versus('A_L' if w<u else 'A_H','Q',True,(j,a))
    yield from versus('A_R','AR',w!=wr and o<=min(w,wr),(s.visit('WR').j,a),nw)
    yield from versus('A_2','A2',h>u and w!=h and o<=min(w,h),(s.visit('J').j,a))
    if 'Q' not in books:
        return
    b=int('B' in books)
    yield 'B_Q','Q',j,0,b
    if j>=3:
        v=max(z[1:j-1])
        if 'BY' in books:
            yield 'B_T','BY',j,0,b
        for label,other,lev,length in [('B_R','BR',tr,nw),('B_2','B2',p,0)]:
            if z[0]<=min(t,lev) and max(t,lev)<u:
                require((bool(b)!=(other in books))==(min(t,lev)<v<=max(t,lev)),'pivot order')
                yield from versus(label,other,True,(j,j),length)
        if t<u and v>t:
            yield 'B_I','Q',j,0,int(z[0]<=t)
        if b:
            r=s.visit('T').j
            if r<=j-2:
                yield 'B_H','B',j,0,int(all(c>t for c in z[r:j-1]))
    if m>u:
        c=int('C' in books)
        yield 'C_Q','Q',j,0,c
        if j<=4 and z[j-1]<=m:
            yield 'C_F','Q',j,0,c
            if z[j]<=m:
                yield 'C_L','Q',j,0,c
        if z[j-1]>m:
            yield 'C_K','Q',j,0,c
        for label,other,lev,length in [('C_R','CR',mr,nm),('C_2','C2',h,0)]:
            if lev>u and m!=lev:
                require((bool(c)!=(other in books))==(min(m,lev)<z[-1]<=max(m,lev)),'monthly')
                yield from versus(label,other,True,(j,j),length)


def count(rows):
    return dict(n=len(rows),dates=len({q.day for q in rows}),tickers=len({q.p for q in rows}))


def validate(label,rows):
    require(label in LABELS and len({q.day.year<=2018 for q in rows})<=1 and
            len(set((q.p,q.day) for q in rows))==len(rows),'mixed or duplicate')
    for q in rows:
        require(type(q.group) is int and q.group in (0,1) and q.p in PAPERS and
                type(q.early) is type(q.complete) is bool and TRADE.date()<=q.day<=END.date()
                and q.day.weekday()<5 and type(q.j) is int and 1<=q.j<=5 and
                type(q.length) is int and 0<=q.length<=23 and
                (q.length>0)==label.endswith('_R') and (label=='C_R' or q.length<=5) and
                isinstance(q.exact,Q) and all(type(z) is float and math.isfinite(z)
                for z in (q.money,q.fresh,q.gross,q.fee,q.rf)) and q.fee>=0,'case domain')


def stats(side):
    """List of (campaign, weight). Weights never enter the cash ledger."""
    rows=[r for r,z in side]
    mass=sum((z for r,z in side),Q())
    levels=None
    if mass:
        levels={k:sum(Q(getattr(q,k))*z for q,z in side)/(mass*Q(WEIGHT)) for k in FIELDS}
        levels['x']=levels['money']-levels['rf']
        levels={k:str(v) for k,v in levels.items()}
    return dict(**count(rows),mass=str(mass),levels=levels)


def matched(label,rows):
    validate(label,rows)
    cells=defaultdict(lambda:[[],[]])
    for q in rows:
        cells[q.cell][q.group].append(q)
    sizes={k:min(map(len,g)) for k,g in cells.items()}
    mass=sum(sizes.values())
    profiles=[]
    for i in range(2):
        before=[(r,Q(1)) for r in rows if r.group==i]
        kept=[(r,z) for r,z in before if sizes[r.cell]]
        lost=[(r,z) for r,z in before if not sizes[r.cell]]
        weighted=[(r,Q(sizes[r.cell],len(cells[r.cell][i]))) for r,z in kept]
        details={k:stats(group) for k,group in
                 [('before',before),('kept',kept),('lost',lost),('weighted',weighted)]}
        require(details['weighted']['mass']==str(mass),'balance')
        profiles.append(details)
    support=all(g['kept']['dates']>=20 and g['kept']['tickers']>=5 for g in profiles)
    result=dict(weight=mass,groups=profiles,cells=len(cells),common=sum(x>0 for x in sizes.values()),
                status='SUPPORTED' if support else 'INSUFFICIENT')
    if not mass:
        return dict(result,values=None,deltas=None)
    # Independent aggregation by cells, reducing exact values before assigning group weights.
    values=[]
    for i in range(2):
        side=[]
        for key in FIELDS[:3]:
            amount=sum(m*sum(Q(getattr(r,key)) for r in cells[h][i])/len(cells[h][i])
                       for h,m in sizes.items() if m)
            value=amount/(mass*Q(WEIGHT))
            require(str(value)==profiles[i]['weighted']['levels'][key],'arithmetic')
            side.append(value)
        values.append(side)
    delta=[a-b for a,b in zip(values[1],values[0])]
    signs=[(v>0)-(v<0) for v in delta]
    contrast=dict(ratios=[[str(t.numerator),str(t.denominator)] for t in delta],
                  signs=signs,agreement=len(set(signs))==1)
    return dict(result,values=[[str(x) for x in v] for v in values],deltas=[contrast])


def folds(rows,part):
    years=range(2015,2019) if part==1 else range(2019,2022)
    require(part in (1,2) and all(q.day.year in years for q in rows),'part')
    for y in years:
        yield str(y),[r for r in rows if r.day.year!=y]
    for p in PAPERS:
        yield p,[r for r in rows if r.p!=p]


def totals(rec):
    if not rec['weight']:
        require(rec['values'] is None and rec['deltas'] is None,'empty')
        return (Q(0),)*10
    nums=[Q(x) for row in rec['values'] for x in row]
    diffs=[Q(int(x),int(y)) for x,y in rec['deltas'][0]['ratios']]
    require(diffs==[a-b for a,b in zip(nums[3:],nums[:3])],'contrast')
    return tuple(rec['weight']*x for x in (Q(1),*nums,*diffs))


def check_folds(full,others,part):
    require(part in (1,2),'part')
    years=[str(y) for y in (range(2015,2019) if part==1 else range(2019,2022))]
    require(set(others)==set(years)|set(PAPERS),'exclusions')
    for group in (years,PAPERS):
        values=[totals(others[k]) for k in group]
        require(tuple(map(sum,zip(*values)))==tuple((len(group)-1)*x for x in totals(full)),
                'mass and numerators')
        require(all(0<=others[k]['weight']<=full['weight'] for k in group),'support monotonicity')


def cell_report(label,rows,aggregate):
    """Report each real cell only. Sums in slot units, averages and contributions per nominal."""
    validate(label,rows)
    tables=defaultdict(lambda:[[],[]])
    for r in rows:
        tables[r.cell][r.group].append(r)
    sizes={h:min(len(g[0]),len(g[1])) for h,g in tables.items()}
    w=sum(sizes.values())
    require(w==aggregate['weight'] and len(sizes)==aggregate['cells'] and
            sum(m>0 for m in sizes.values())==aggregate['common'],'cell inventory')
    report=[]
    for i in range(2):
        audit={k:Q(0) for k in (*FIELDS,'x')}
        for h,pair in sorted(tables.items()):
            side=pair[i]
            if not side:
                continue
            n=len(side)
            mass=sizes[h]
            payment={k:sum(Q(getattr(q,k)) for q in side) for k in FIELDS}
            payment['x']=payment['money']-payment['rf']
            mean={k:a/(n*Q(WEIGHT)) for k,a in payment.items()}
            value=None
            if mass:
                value={k:m*mass/w for k,m in mean.items()}
                for k,v in value.items():
                    audit[k]+=v
            report.append(dict(side=i,cell=h,n=n,opposite=len(pair[1-i]),
                mass=mass,weight=Q(mass,n),sums=payment,mean=mean,contribution=value))
        if w:
            require({k:str(v) for k,v in audit.items()}==
                    aggregate['groups'][i]['weighted']['levels'],'conditional levels')
    require(sum(v['n'] for v in report)==len(rows),'unreported observations')
    return report


def decompose(positive,negative):
    """Exact arithmetic on immutable component sums before the official accumulation.
    Entries are dictionaries of appointment key -> (gross, fee, allocated usage cost).
    """
    shared=positive.keys()&negative.keys()
    def summary(data,keys):
        gross,fee,rf=[sum((Q(data[k][i]) for k in keys),Q()) for i in range(3)]
        return dict(n=len(keys),gross=gross,fee=fee,rf=rf,net=gross-fee,x=gross-fee-rf)
    def difference(a,b):
        return {k:a[k]-b[k] for k in a}
    all_left=summary(positive,positive)
    all_right=summary(negative,negative)
    common_left=summary(positive,shared)
    common_right=summary(negative,shared)
    added=summary(positive,positive.keys()-shared)
    lost=summary(negative,negative.keys()-shared)
    common=difference(common_left,common_right)
    delta=difference(all_left,all_right)
    require(all(delta[k]==added[k]-lost[k]+common[k] for k in delta),'exchange identity')
    return dict(left=all_left,right=all_right,kept_left=common_left,kept_right=common_right,
                changed=common,added=added,lost=lost,delta=delta,
                fraction=-delta['fee']/delta['net'] if delta['net'] else None)
