"""Directed integers scaled by 10**p. No binary logs or epsilon tie breaks."""
from fractions import Fraction as F
from decimal import Decimal as D, localcontext, ROUND_CEILING, ROUND_FLOOR
from functools import lru_cache, reduce
from math import gcd,lcm
from collections import Counter

def encl(x,p):
    n=x.numerator*10**p
    d=x.denominator
    return n//d,-((-n)//d)

@lru_cache(maxsize=300000)
def lg(x,p):
    if x==1:return (0,0)
    assert x>0
    with localcontext() as ctx:
        ctx.prec=p+12
        ctx.rounding=ROUND_FLOOR
        a=(D(x.numerator)/D(x.denominator)).ln().next_minus()
        ctx.rounding=ROUND_CEILING
        b=(D(x.numerator)/D(x.denominator)).ln().next_plus()
    return encl(F(a),p)[0],encl(F(b),p)[1]

def pow_equal(terms):
    # Positive rational bases, rational powers. Cancel common factors symbolically.
    den=lcm(*(c.denominator for c in terms.values())) if terms else 1
    exps=Counter()
    for x,c in terms.items():
        n=int(c*den)
        exps[x.numerator]+=n
        exps[x.denominator]-=n
    exps.pop(1,None)
    while True:
        exps=Counter({x:y for x,y in exps.items() if y})
        if not exps:return True
        pair=None
        for a,b in list(exps.items()):
            for x,y in list(exps.items()):
                if b*y<0:
                    g=gcd(a,x)
                    if g!=1:
                        pair=a,x,g;break
            if pair:break
        if not pair:return False
        a,x,g=pair
        ca,cx=exps.pop(a),exps.pop(x)
        if a!=g:exps[a//g]+=ca
        if x!=g:exps[x//g]+=cx
        exps[g]+=ca+cx

class Expr:
    """Linear combination of rational or log terms, with outward integer bounds."""
    def __init__(self,terms=()):
        self.items=list(terms)
    def __add__(self,y):
        return Expr(self.items+y.items)
    def scale(self,f):
        if not f:return Expr()
        return Expr((a,b,c*f) for a,b,c in self.items)
    def __sub__(self,y):
        return self+y.scale(-1)
    def bound(self,p=48):
        lo=hi=0
        for a,b,c in self.items:
            if not c:continue
            u,v=encl(a,p)
            x,y=lg(b,p)
            u+=x;v+=y
            if c<0:u,v=v,u
            lo+=u*c.numerator//c.denominator
            hi+=-((-v*c.numerator)//c.denominator)
        return lo,hi
    def sign(self):
        for p in (48,96,192,384,768,1536):
            low,high=self.bound(p)
            if low>0:return 1
            if high<0:return -1
            if p==48:
                terms=Counter()
                for a,b,c in self.items:terms[b]+=c
                if pow_equal(terms):
                    q=sum((a*c for a,b,c in self.items),F(0))
                    return int(q>0)-int(q<0)
        raise ArithmeticError('unresolved')
    def val(self):
        a,b=self.bound()
        s=self.sign() if a<=0<=b else 1 if a>0 else -1
        if s==0:return 0.
        for p in (48,96,192,384,768,1536):
            a,b=self.bound(p)
            if a*b>0:return (a+b)/(2*10**p)
        raise ArithmeticError('unresolved')

def atom(q=0,b=1):return Expr([(F(q),F(b),1)])
def join(it):return Expr(t for x in it for t in x.items)
def loss(x):return atom(x-1,1/x)
def best(values):
    i=0
    for j in range(1,len(values)):
        if (values[j]-values[i]).sign()<0:i=j
    return (5,22,63)[i]
