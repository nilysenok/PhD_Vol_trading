"""Reconcile common-state executed controls and two-sided coverage before economics."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from datetime import date
from itertools import groupby
import math

from r05_adapter import require


@dataclass(frozen=True)
class Case:
    date: str
    paper: str
    slot: int
    layers: tuple
    allowed: bool
    money: float

    @property
    def stratum(self):
        return self.part, self.paper, self.slot, *self.layers

    @property
    def part(self):
        day = date.fromisoformat(self.date)
        require(day.isoformat()==self.date and date(2015,1,1)<=day<=date(2021,12,30),'trade date')
        return 'R1' if day.year<=2018 else 'R2'


def one_part(rows):
    require(len({q.part for q in rows})<=1,'mixed R1 and R2')


def count(rows):
    return dict(n=len(rows),dates=len({x.date for x in rows}),tickers=len({x.paper for x in rows}))


def screen(rows):
    one_part(rows)
    require(len({(q.date,q.paper) for q in rows})==len(rows),'duplicated opportunity')
    require(all(math.isfinite(q.money) and 4<=q.slot<=10 and '2015-01-01'<=q.date<='2021-12-30'
                for q in rows),'non-finite sample')
    grouped = defaultdict(lambda:[[],[]])
    for q in rows:
        grouped[q.stratum][int(q.allowed)].append(q)
    valid = [g for g in grouped.values() if all(g)]
    out = {'raw':[], 'matched':[], 'loss':[], 'cells':len(grouped),'common':len(valid)}
    enough = True
    for side in range(2):
        subset = [q for q in rows if q.allowed==side]
        common = [q for g in valid for q in g[side]]
        seen = count(common)
        enough &= seen['dates']>=20 and seen['tickers']>=5
        out['raw'].append(count(subset))
        out['matched'].append(seen)
        out['loss'].append(1-len(common)/len(subset) if subset else None)
    def mean(g):
        return math.fsum(q.money for q in g)/len(g)
    n = sum(min(map(len,g)) for g in valid)
    total = math.fsum((mean(y)-mean(x))*min(len(x),len(y)) for x,y in valid)
    return dict(out,weight=n,contrast=total/n if n else None,
                status='SUPPORTED' if enough else 'INSUFFICIENT')


def verify(rows):
    """Independent sort/group scan, exact rational means for binary64 money."""
    one_part(rows)
    ordered = sorted(rows,key=lambda x:(x.paper,x.slot,x.layers,x.date))
    cells = list(list(values) for _,values in groupby(ordered,key=lambda x:(x.paper,x.slot,x.layers)))
    eligible,excluded,weights = [],[],[]
    weighted = Fraction()
    for c in cells:
        yes,no = [v for v in c if v.allowed],[v for v in c if not v.allowed]
        if yes and no:
            eligible.extend(yes)
            excluded.extend(no)
            k = min(len(yes),len(no))
            weights.append(k)
            for term in yes:
                weighted += k*Fraction(term.money)/len(yes)
            for term in no:
                weighted -= k*Fraction(term.money)/len(no)
    def shape(group):
        return dict(n=len(group),dates=len(set(v.date for v in group)),
                    tickers=len(set(v.paper for v in group)))
    before = [shape([r for r in rows if r.allowed==s]) for s in (False,True)]
    after = [shape(g) for g in (excluded,eligible)]
    enough = min(t['dates'] for t in after)>=20 and min(t['tickers'] for t in after)>=5
    return dict(raw=before,matched=after,loss=[1-b['n']/a['n'] if a['n'] else None
                                            for a,b in zip(before,after)],
                cells=len(cells),common=len(weights),weight=sum(weights),
                contrast=float(weighted/sum(weights)) if weights else None,
                status='SUPPORTED' if enough else 'INSUFFICIENT')


def both(rows):
    one_part(rows)
    a,b = screen(rows), verify(rows)
    for k in a:
        if k=='contrast' and a[k] is not None:
            require(abs(a[k]-b[k])<=2e-12 and (a[k]>0)==(b[k]>0) and (a[k]<0)==(b[k]<0),
                    'weighted differences')
        else:
            require(a[k]==b[k],'count mismatch '+k)
    return a
