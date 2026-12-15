"""Price regressors: only their logarithms get one binary64 rounding."""
import math
from fractions import Fraction
import numeric as nu
from numeric import I,fraction as Q,log_ratio


def round_log(value):
    value=Q(value)
    if value<=0:raise ValueError('nonpositive log input')
    if value==1:return 0.
    for p in (64,96,160,256,512):
        x=log_ratio(value,Fraction(1),p)
        lo,hi=float(x.lo),float(x.hi)
        if lo==hi:return lo
    raise ArithmeticError('unresolved once-rounded log')


def prices(row):
    values=tuple(row[k] for k in ('B','XP','T'))
    if not all(isinstance(v,float) and math.isfinite(v) and v>0 for v in values):
        raise ValueError('canonical finite positive binary64 prices required')
    return tuple(map(Q,values))


def build(row,C):
    B,XP,T=prices(row)
    if C<=0:raise ValueError('positive common C')
    return tuple(Q(round_log(r)) for r in (B/C,XP/B,T/XP))


def price_slope(row):
    B,XP,_=prices(row)
    return 1-B/XP
