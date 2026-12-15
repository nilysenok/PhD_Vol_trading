"""Exact reduced-rational addition; no data or rounding."""
from fractions import Fraction
from math import gcd


def add(a,b):
    a,b=Fraction(a),Fraction(b)
    da,db=a.denominator,b.denominator
    g=gcd(da,db)
    left=da//g
    num=a.numerator*(db//g)+b.numerator*left
    cancel=gcd(num,g)
    return Fraction(num//cancel,left*(db//cancel),_normalize=False)


def tree_sum(values):
    values=list(values)
    if not values:return Fraction(0)
    while len(values)>1:
        paired=[add(values[i],values[i+1]) for i in range(0,len(values)-1,2)]
        if len(values)%2:paired.append(values[-1])
        values=paired
    return values[0]
