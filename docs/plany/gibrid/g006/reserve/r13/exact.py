"""Directed log bounds and exact comparisons of rational-linear log forms."""
from decimal import Decimal as D, Context, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as Q
from functools import lru_cache
from math import gcd


@lru_cache(maxsize=12)
def contexts(precision):
    return (Context(prec=precision,rounding=ROUND_FLOOR),
            Context(prec=precision,rounding=ROUND_CEILING), Context(prec=precision))


@lru_cache(maxsize=160000)
def log_bounds(x,precision=48):
    if x==1:
        return Q(0),Q(0)
    if x<=0:
        raise ValueError('log domain')
    low,high,mid=contexts(precision)
    a,b=D(x.numerator),D(x.denominator)
    return (Q(mid.next_minus(mid.ln(low.divide(a,b)))),
            Q(mid.next_plus(mid.ln(high.divide(a,b)))))


def unity(terms):
    """Prove product p**c=1 via gcd splitting, without huge exponents."""
    basis={}
    def add(x,c):
        if x>1:
            v=basis.get(x,0)+c
            if v:
                basis[x]=v
            else:
                basis.pop(x,None)
    for p,c in terms:
        add(p.numerator,c)
        add(p.denominator,-c)
    while basis:
        a,c=basis.popitem()
        for b in list(basis):
            g=gcd(a,b)
            if g>1:
                d=basis.pop(b)
                add(a//g,c);add(b//g,d);add(g,c+d)
                break
        else:
            return False
    return True


def resolve(q,terms,proofs=None,label=''):
    """Sign of q+sum c*ln(p) with exact rational q,c,p."""
    combined={}
    for p,c in terms:
        if p!=1:
            combined[p]=combined.get(p,0)+c
    compact=[(p,c) for p,c in combined.items() if c]
    for prec in (48,96,192,384,768,1536):
        lo=hi=q
        for p,c in compact:
            a,b=log_bounds(p,prec)
            lo+=c*(a if c>0 else b)
            hi+=c*(b if c>0 else a)
        if lo>0 or hi<0:
            return 1 if lo>0 else -1
        if not q and prec==48 and unity(compact):
            if proofs is not None:
                proofs.append(dict(label=label,proof='gcd_product_unity' if compact else 'exact_cancellation',
                                   nonzero_log_coefficients=len(compact)))
            return 0
    raise ArithmeticError('unresolved strict sign '+label)


