"""Cross-check weighted effects in two exact representations of actual binary64 campaigns."""
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from math import gcd,isfinite

from candidate.support import screen,verify
from capital05_money import WEIGHT
from r05_adapter import require


def mean_gap(cases):
    """Sort by stratum and accumulate full group sums without first converting to floats."""
    by=lambda q:q.stratum
    size=Fraction.from_float(WEIGHT)
    total=Fraction(0)
    weight=0
    for _,rows in groupby(sorted(cases,key=by),key=by):
        sides=([],[])
        for row in rows:
            sides[int(row.allowed)].append(Fraction.from_float(row.money))
        no,yes=sides
        w=min(len(no),len(yes))
        if w:
            total+=w*(sum(yes)/len(yes)-sum(no)/len(no))
            weight+=w
    if not weight:
        return None
    contrast=total/(size*weight)
    return contrast.numerator,contrast.denominator


def integer_gap(cases):
    """Count first, then sum each observation weighted by its class's exact coefficient."""
    counts=defaultdict(lambda:[0,0])
    def key(q):
        return q.part,q.paper,q.slot,q.layers
    for item in cases:
        counts[key(item)][int(item.allowed)]+=1
    mass=sum(min(v) for v in counts.values())
    if not mass:
        return None
    num,den=0,1
    scale_num,scale_den=WEIGHT.as_integer_ratio()
    for item in cases:
        group=counts[key(item)]
        w=min(group)
        if not w:
            continue
        a,b=item.money.as_integer_ratio()
        a*=w*(1 if item.allowed else -1)
        b*=group[int(item.allowed)]
        factor=gcd(den,b)
        num,den=num*(b//factor)+a*(den//factor),den*(b//factor)
    num*=scale_den
    den*=scale_num*mass
    factor=gcd(num,den)
    return num//factor,den//factor


def matched(cases):
    """The input amount is the full unscaled campaign result as saved by that role."""
    require(all(type(q.money) is float and isfinite(q.money) and
                type(q.allowed) is bool for q in cases),'binary64 campaign')
    a=screen(cases)
    b=verify(cases)
    # Retain both legacy coverage checks. Their floating estimates are diagnostics only.
    old=a.pop('contrast')
    old_exact=b.pop('contrast')
    require(a==b,'coverage disagreement')
    left,right=mean_gap(cases),integer_gap(cases)
    require(left==right and (left is None)==(a['weight']==0),'exact contrast disagreement')
    ratio=sign=value=None
    if left is not None:
        n,d=left
        require(d>0 and gcd(n,d)==1,'canonical contrast')
        ratio=[str(n),str(d)]
        sign=(n>0)-(n<0)
        value=n/d
        require(isfinite(value) and sign==(value>0)-(value<0),'lost displayed sign')
        require(abs(old/WEIGHT-value)<=2.e-12 and
                abs(old_exact/WEIGHT-value)<=2.e-12,'contrast scale')
    return dict(a,ratio=ratio,sign=sign,contrast=value)
