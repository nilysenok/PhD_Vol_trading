"""Certified ratio of two independently bounded positive expressions."""
from fractions import Fraction as Q
from numeric import Expression as E
from export18 import endpoints

def ratio(a,b):
    if b.sign()==0:
        if a.sign()!=0:raise ValueError('nonzero/zero')
        return endpoints(0,0)
    if b.sign()<0 or a.sign()<0:raise ValueError('positive ratio expected')
    for p in (32,64,128,256,512,1024,2048):
        al,ah=a.bounds(p);bl,bh=b.bounds(p)
        if bl<=0:continue
        lo,hi=max(Q(0),al)/bh,ah/bl;scale=10**p
        l=lo*scale;h=hi*scale
        return endpoints(Q(l.numerator//l.denominator,scale),Q(-((-h.numerator)//h.denominator),scale))
    raise ArithmeticError('uncertified positive denominator')
