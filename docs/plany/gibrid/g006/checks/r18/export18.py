"""Finite decimal certificates; midpoint is exact integer/rational arithmetic."""
from fractions import Fraction as Q
from numeric import Expression as E


def finite(q):
    q=Q(q);d=q.denominator
    twos=(d&-d).bit_length()-1;d>>=twos;fives=0
    while d%5==0:d//=5;fives+=1
    if d!=1:return None
    scale=max(twos,fives);num=q.numerator*2**(scale-twos)*5**(scale-fives)
    sign='-'if num<0 else'';s=str(abs(num))
    if scale:s=s.zfill(scale+1);s=s[:-scale]+'.'+s[-scale:]
    return sign+s


def endpoints(lo,hi):
    lo,hi=Q(lo),Q(hi)
    if lo>hi:raise ValueError('reversed interval')
    a,b,p=finite(lo),finite(hi),finite((lo+hi)/2)
    if None in (a,b,p):raise ValueError('nonfinite decimal endpoints')
    assert Q(a)<=Q(p)<=Q(b)
    return dict(status='exact'if lo==hi else'interval',point=p,lo=a,hi=b,
                reason='zero'if lo==hi==0 else'terminating_rational'if lo==hi else'directed')


def metric(value=None,reason=None):
    if value is None:
        if not reason:raise ValueError('NA reason required')
        return dict(status='NA',point=None,lo=None,hi=None,reason=reason)
    if not isinstance(value,E):
        q=Q(value);d=finite(q)
        if d is not None:return endpoints(q,q)
        value=E(q)
    s=value.sign()
    if s==0:return endpoints(0,0)
    if not value.logs:
        d=finite(value.value)
        if d is not None:return endpoints(value.value,value.value)
    for precision in (32,64,128,256,512,1024,2048):
        lo,hi=value.bounds(precision)
        if(s>0 and lo>0)or(s<0 and hi<0):return endpoints(lo,hi)
    raise ArithmeticError('uncertified metric sign')
