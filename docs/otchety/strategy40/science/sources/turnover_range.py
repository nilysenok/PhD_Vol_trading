"""Sharp bounds for an unknown print-weighted price. No market data or simulations."""
from fractions import Fraction as Q
from typing import NamedTuple


class Bounds(NamedTuple):
    quantity: int
    minimum: int
    maximum: int

    def vwap(self):
        return Q(self.minimum,self.quantity), Q(self.maximum,self.quantity)

    def above(self,price):
        """Strict comparison of price to VWAP for all feasible tapes."""
        if type(price) not in (int,Q):
            raise ValueError('exact price required')
        if self.maximum<price*self.quantity:
            return True
        if self.minimum>=price*self.quantity:
            return False
        return None


def interval(o,h,l,c,n,discrete=True):
    """Integer price ticks and a common smallest volume unit. No empty bars."""
    if type(discrete) is not bool or any(type(x) is not int or x<=0 for x in (o,h,l,c,n)):
        raise ValueError('unit')
    if not (l<=o<=h and l<=c<=h):
        raise ValueError('range')
    if h==l or not discrete:
        return Bounds(n,n*l,n*h)
    required=[o,c]
    for price in (l,h):
        if price not in required:
            required.append(price)
    spare=n-len(required)
    if spare<0:
        raise ValueError('volume cannot realize OHLC')
    return Bounds(n,sum(required)+l*spare,sum(required)+h*spare)


def combined(items):
    items=list(items)
    if not items or not all(isinstance(z,Bounds) for z in items):
        raise ValueError('no observations')
    return Bounds(*(sum(v) for v in zip(*items)))


def known(bounds,turnover):
    if type(turnover) is not int or not bounds.minimum<=turnover<=bounds.maximum:
        raise ValueError('outside bounds or incompatible unit')
    return Q(turnover,bounds.quantity)
