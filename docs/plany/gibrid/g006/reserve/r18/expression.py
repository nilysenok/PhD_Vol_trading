"""Exact-zero certificates for rational plus rationally weighted logarithms."""
from fractions import Fraction
from math import gcd
from collections import defaultdict
from rational_sum import tree_sum
import numeric as nu
from numeric import I, fraction as Q, total, log_ratio


def zero_log(terms):
    """gcd refinement, no integer factorisation or numerical epsilon."""
    basis=defaultdict(Fraction)
    for coeff,ratio in terms:
        ratio=Q(ratio)
        basis[ratio.numerator]+=coeff
        basis[ratio.denominator]-=coeff
    while True:
        basis={a:c for a,c in basis.items() if a!=1 and c}
        keys=list(basis)
        pair=None
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                d=gcd(a,b)
                if d!=1:
                    pair=(a,b,d)
                    break
            if pair:
                break
        if pair is None:
            return not basis
        a,b,d=pair
        ca,cb=basis.pop(a),basis.pop(b)
        basis=defaultdict(Fraction,basis)
        basis[d]+=ca+cb
        basis[a//d]+=ca
        basis[b//d]+=cb


def evaluate(rational, terms):
    rational=Q(rational)
    terms=[(Q(c),Q(r)) for c,r in terms if c and r!=1]
    prior=nu.PREC
    try:
        for p in (prior,128,256,512):
            nu.PREC=p
            result=I.of(rational)+total(c*log_ratio(r,Fraction(1),p) for c,r in terms)
            if result.lo>0 or result.hi<0 or result.lo==result.hi==0:
                return result
            if rational==0 and zero_log(terms):
                return I.of(0)
        raise ArithmeticError('uncertified aggregate rational-logarithmic sign')
    finally:
        nu.PREC=prior


def gains(items):
    """Items (exact weight,Y,F_W,F_R); exact rationals only if needed."""
    estimate=total(w*nu.gain(y,b,f) for w,y,b,f in items)
    if estimate.lo>0 or estimate.hi<0 or estimate.lo==estimate.hi==0:
        return estimate
    q=tree_sum(w*y*(1/b-1/f) for w,y,b,f in items)
    return evaluate(q,[(w,b/f) for w,y,b,f in items])
