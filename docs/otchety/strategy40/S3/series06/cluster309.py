"""Descriptive conditions of CLUSTERS for already observed primary contrasts."""
from fractions import Fraction


def cluster(coverage):
    series=coverage['series']
    m=len(series)
    assert m in (48,36) and len(coverage['affected'])==m
    x=[Fraction.from_float(float(v)) if a else Fraction(0)
       for v,a in zip(series,coverage['affected'])]
    starts=sorted(sum(x[(s+i)%m] for i in range(3)) for s in range(m))
    assert sum(starts)==sum(x)*3
    # Error bound only for the specified input magnitude.
    safe=max(map(abs,x))<=100
    size=14 if m==48 else 13
    def high(k):
        return sum(starts[:-k])+Fraction(m-k,10**10)
    return dict(bound_ok=safe,positive=sum(v>0 for v in x),mask=sum(coverage['affected']),
                without_month=float(sum(x)-max(x)),without_two=float(sum(sorted(x)[:-2])),
                worst=float(starts[0]),best=float(starts[-1]),
                start3=float(sum(starts[:-3])),start3_upper=float(high(3)) if safe else None,
                fixed_blocked=safe and high(3)<=0,random_blocked=safe and high(size)<=0,
                start_limit=float(sum(starts[:-size])),negative=sum(v<=0 for v in starts))
