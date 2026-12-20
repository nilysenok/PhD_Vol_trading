"""Witness in the source field before the IRAO conversion. Open bounds stay open."""
from fractions import Fraction as Q
import math
from decimal import Decimal
import struct
import sys


def quote(x,unit,binary):
    return Q(x/unit) if binary else Q(str(x))/unit


def exists(unit,binary,low,lc,high,hc):
    """First admissible shortest decimal at the lower end, then check the upper end."""
    def valid(x):
        return 0<x<=sys.float_info.max and (quote(x,unit,binary)>=low if lc
                                           else quote(x,unit,binary)>low)
    if low>high or (low==high and not (lc and hc)):
        return False
    try:
        x=max(0.,float(low*unit))
    except OverflowError:
        x=sys.float_info.max
    while not valid(x):
        if x>=sys.float_info.max:
            return False
        x=math.nextafter(x,math.inf)
    while valid(math.nextafter(x,0.)):
        x=math.nextafter(x,0.)
    return quote(x,unit,binary)<=high if hc else quote(x,unit,binary)<high


def author(unit,binary,p,g,u,h,l,v,zlo,zhi):
    top=quote(sys.float_info.max,unit,binary)
    left,right=[(0,10),(10,50),(50,None)][g-1]
    result=[]
    for neg,cuts in [(False,((u,False,h,True),(h,False,top,True))),
                     (True,((0,False,l,False),(l,False,p,False))),
                     (False,((p,False,u,False),(u,False,top,True)))]:
        a,b=p*left/10000,p*right/10000 if right else None
        lo,lo_eq,hi,hi_eq=((p-b if b else 0,True,p-a,left==0) if neg else
                          (p+a,left==0,p+b if b else top,True))
        result.append(all(exists(unit,binary,max(x,lo),(x<lo or xc) and (lo<x or lo_eq),
                                 min(y,hi),(hi<y or yc) and (y<hi or hi_eq))
                          for x,xc,y,yc in cuts))
    free=fixed=forced=0
    for bit,j in zip((1,2,4),(max(h,u),p,u)):
        if v<=j:
            forced|=bit
        elif exists(unit,binary,j,False,v,True) and exists(unit,binary,v,False,top,True):
            free|=bit
            if (exists(unit,binary,max(j,zlo),zlo>j,min(v,zhi),True)
                    and exists(unit,binary,max(v,zlo),zlo>v,zhi,True)):
                fixed|=bit
    return (*result,free,fixed,forced)


def peer(unit,binary,p,g,u,h,l,v,zlo,zhi):
    """Independent unsigned-bit bisection. Endpoints are indices of representable quotes."""
    stop=0x7ff0000000000000
    cuts={}
    def first(level,strict=True):
        if (level,strict) in cuts:
            return cuts[level,strict]
        a,b=1,stop
        while a<b:
            i=(a+b)//2
            f=struct.unpack('>d',i.to_bytes(8,'big'))[0]
            val=Q(f/unit) if binary else Q(Decimal(repr(f)))/unit
            x=val.numerator*level.denominator
            y=level.numerator*val.denominator
            if x>y or x==y and not strict:
                b=i
            else:
                a=i+1
        cuts[level,strict]=a
        return a
    pos=[first(p,False),first(p*1001/1000),first(p*201/200),stop]
    neg=[first(p),first(p*999/1000,False),first(p*199/200,False),1]
    def available(lo,hi):
        return max(lo,pos[g-1])<min(hi,pos[g])
    def below(lo,hi):
        return max(lo,neg[g])<min(hi,neg[g-1])
    ah=(available(first(u),first(h)) and available(first(h),stop))
    cl=below(1,first(l,False)) and below(first(l),first(p,False))
    ch=available(first(p),first(u,False)) and available(first(u),stop)
    widths=[0]*3
    for i,level in enumerate([h if h>u else u,p,u]):
        if not level<v:
            widths[2]+=2**i
        elif first(level)<first(v)<stop:
            widths[0]+=2**i
            if max(first(level),first(zlo,False))<first(v)<first(zhi):
                widths[1]+=2**i
    return ah,cl,ch,*widths
