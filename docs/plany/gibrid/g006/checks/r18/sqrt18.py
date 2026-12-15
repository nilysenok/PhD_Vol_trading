"""Independent mean17-root RMSE, with finite directed decimal endpoints."""
from fractions import Fraction as Q
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING
from math import isqrt
from export18 import endpoints
from math18 import total

def root_interval(x,p):
    x=Q(x)
    if x<0:raise ValueError('negative square')
    a,b=isqrt(x.numerator),isqrt(x.denominator)
    if a*a==x.numerator and b*b==x.denominator:return Q(a,b),Q(a,b)
    with localcontext()as c:
        c.prec=p;c.rounding=ROUND_FLOOR;lo=c.divide(Decimal(x.numerator),Decimal(x.denominator))
        c.rounding=ROUND_CEILING;hi=c.divide(Decimal(x.numerator),Decimal(x.denominator))
        return Q(c.next_minus(c.sqrt(lo))),Q(c.next_plus(c.sqrt(hi)))

def mean_roots(values):
    if len(values)!=17:raise ValueError('RMSE requires17 names')
    roots=[root_interval(x,80)for x in values]
    lo=total(a for a,b in roots)/17;hi=total(b for a,b in roots)/17
    # Sums/division may not terminate in base10. Directed final grid is mandatory.
    scale=10**90
    a=(lo*scale).numerator//(lo*scale).denominator
    t=hi*scale;b=-((-t.numerator)//t.denominator)
    return endpoints(Q(a,scale),Q(b,scale))
