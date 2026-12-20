"""Conservative arithmetic on rounded published figures only."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re


@dataclass(frozen=True)
class Bounds:
    low: Q
    high: Q

    def __post_init__(self):
        if self.low>self.high:
            raise ValueError('reversed interval')

    @classmethod
    def point(cls,n):
        if type(n) not in (int,Q):
            raise ValueError('exact value required')
        return cls(Q(n),Q(n))

    def __neg__(self):
        return Bounds(-self.high,-self.low)

    def __add__(self,other):
        other=as_bounds(other)
        return Bounds(self.low+other.low,self.high+other.high)

    __radd__=__add__

    def __sub__(self,other):
        return self+(-as_bounds(other))

    def __rsub__(self,other):
        return as_bounds(other)+(-self)

    def __mul__(self,other):
        other=as_bounds(other)
        ends=[a*b for a in (self.low,self.high) for b in (other.low,other.high)]
        return Bounds(min(ends),max(ends))

    __rmul__=__mul__

    def __truediv__(self,other):
        other=as_bounds(other)
        if other.low<=0<=other.high:
            raise ZeroDivisionError('interval contains zero')
        return self*Bounds(1/other.high,1/other.low)

    def sign(self):
        if self.high<0:
            return -1
        if self.low>0:
            return 1
        return 0 if self.low==self.high==0 else None

    def contains(self,number):
        return self.low<=number<=self.high

    def overlaps(self,other):
        other=as_bounds(other)
        return self.low<=other.high and other.low<=self.high

    def mid(self):
        return (self.low+self.high)/2


def as_bounds(x):
    return x if isinstance(x,Bounds) else Bounds.point(x)


def printed(text):
    """Common last decimal rounded to nearest. Plain integers interpreted as rounded too."""
    token=text.strip().replace('−','-').replace(',','.')
    if token in ('','—','н/д'):
        return None
    if not re.fullmatch(r'[+-]?[0-9]+(?:[.][0-9]+)?',token):
        raise ValueError('numeric cell '+text)
    number=Q(token)
    radius=Q(1,2*10**len(token.partition('.')[2]))
    return Bounds(number-radius,number+radius)


def threshold(gross,paid,rf=None):
    """All values on the same notional in bp. Signed shortfall, with funding if known."""
    if gross is None or paid is None:
        return None,None
    fee=as_bounds(paid)-gross
    return fee,fee+rf if rf is not None else None


def per_order(pp,buys,weight):
    """From portfolio percentage points to bp on one purchase, only at known fixed weight."""
    if pp is None or buys is None or weight is None:
        return None
    if type(buys) is not int or buys<0 or as_bounds(weight).low<=0:
        raise ValueError('exposure')
    if buys==0:
        return None
    return as_bounds(pp)*1700/(as_bounds(weight)*buys)


def normalize(left,right,left_load,right_load):
    """Scale both book outcomes linearly to the smaller positive mean load."""
    if None in (left,right,left_load,right_load):
        return None
    a,b=map(as_bounds,(left_load,right_load))
    if min(a.low,b.low)<=0:
        return None
    small=Bounds(min(a.low,b.low),min(a.high,b.high))
    first,second=map(as_bounds,(left,right))
    if a.low>=b.high:
        return first*b/a-second
    if b.low>=a.high:
        return first-second*a/b
    return (first/a-second/b)*small


def separate(total,day,night,direct):
    """Night = direct + remaining evening changes. Missing observations remain missing."""
    if night is None and None not in (total,day):
        night=as_bounds(total)-day
    if None not in (total,day,night) and not as_bounds(total).overlaps(as_bounds(day)+night):
        raise ValueError('non-additive net')
    return night,None if night is None or direct is None else as_bounds(night)-direct
