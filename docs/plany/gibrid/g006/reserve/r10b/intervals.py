"""R10B outward binary64 intervals; no historical inputs or libm logarithms.

Certification is CONDITIONAL on IEEE-754 binary64, round-to-nearest/ties-even,
correctly rounded individual NumPy +,-,*,/ operations, exact frexp, gradual
underflow (no FTZ/DAZ), and unchanged rounding mode throughout a call. No BLAS,
FMA, transcendental libm approximation or reassociation is used. Each ordinary
rounded operation is widened by one representable number on each side.
Underflow is enclosed, not treated as an absent observation. Nonfinite inputs,
intermediate results or outward endpoints stop the computation. Consequently
some extreme finite inputs can conservatively be rejected rather than certified.
Input binary64 values denote exact dyadic rationals, not uncertain measurements.

Logarithms use m*2**k, 1<=m<2, s=(m-1)/(m+1), the terms s..s**33/33,
and 0<=remainder<=2*s**35/(35*(1-s*s)). log(2) uses the same construction
with the interval enclosing exact 1/3. Negative k reverses the endpoints through
ordinary interval multiplication. Checks are smoke tests of the assumptions,
not a formal proof of hardware or the NumPy implementation.
"""
from dataclasses import dataclass
import ctypes
import sys
import numpy as np


def check_environment():
    info=sys.float_info
    if (info.radix,info.mant_dig,info.max_exp,info.min_exp)!=(2,53,1024,-1021):
        raise RuntimeError('binary64 assumptions unavailable')
    try:
        mode=ctypes.CDLL(None).fegetround
        mode.restype=ctypes.c_int
        if mode()!=0:raise RuntimeError('round-to-nearest required')
    except AttributeError as exc:
        raise RuntimeError('cannot verify rounding mode') from exc
    with np.errstate(under='ignore'):
        tiny=np.nextafter(np.float64(0.),np.float64(1.))
        if tiny==0. or np.add(tiny,tiny)!=tiny*2. or np.multiply(tiny,1.)!=tiny:
            raise RuntimeError('gradual underflow required')
        if np.multiply(np.float64(2.)**-1022,np.float64(.5))==0.:
            raise RuntimeError('subnormals flushed')


@dataclass(frozen=True)
class Interval:
    lo: object
    hi: object

    def __post_init__(self):
        a,b=np.broadcast_arrays(np.asarray(self.lo,dtype=np.float64),np.asarray(self.hi,dtype=np.float64))
        if not (np.isfinite(a).all() and np.isfinite(b).all()) or np.any(a>b):
            raise ValueError('finite ordered endpoints required')
        a,b=a.copy(),b.copy();a.flags.writeable=False;b.flags.writeable=False
        object.__setattr__(self,'lo',a);object.__setattr__(self,'hi',b)


def point(x):
    return x if isinstance(x,Interval) else Interval(x,x)


def _next(x,direction):
    with np.errstate(under='ignore',over='ignore',invalid='raise'):
        y=np.nextafter(x,direction)
    if not np.isfinite(y).all():raise OverflowError('outward endpoint is not finite')
    return y


def _op(function,a,b):
    with np.errstate(over='raise',invalid='raise',divide='raise',under='ignore'):
        value=function(a,b)
    if not np.isfinite(value).all():raise OverflowError('nonfinite arithmetic')
    return value


def _broadcast(value,a,b):
    shape=np.broadcast_shapes(a.lo.shape,b.lo.shape)
    if value.lo.shape==shape:return value
    return Interval(np.broadcast_to(value.lo,shape),np.broadcast_to(value.hi,shape))


def add(a,b):
    a,b=point(a),point(b)
    if np.all((a.lo==0.)&(a.hi==0.)):return _broadcast(b,a,b)
    if np.all((b.lo==0.)&(b.hi==0.)):return _broadcast(a,a,b)
    lo=_next(_op(np.add,a.lo,b.lo),-np.inf);hi=_next(_op(np.add,a.hi,b.hi),np.inf)
    lo=np.where((a.lo>=0.)&(b.lo>=0.),np.maximum(lo,0.),lo)
    az=(a.lo==0.)&(a.hi==0.);bz=(b.lo==0.)&(b.hi==0.)
    lo=np.where(az,b.lo,np.where(bz,a.lo,lo))
    hi=np.where(az,b.hi,np.where(bz,a.hi,hi))
    return Interval(lo,hi)


def sub(a,b):
    a,b=point(a),point(b)
    if np.all((a.lo==a.hi)&(b.lo==b.hi)&(a.lo==b.lo)):return point(np.zeros(np.broadcast_shapes(a.lo.shape,b.lo.shape)))
    if np.all((b.lo==0.)&(b.hi==0.)):return _broadcast(a,a,b)
    return Interval(_next(_op(np.subtract,a.lo,b.hi),-np.inf),_next(_op(np.subtract,a.hi,b.lo),np.inf))


def mul(a,b):
    a,b=point(a),point(b)
    if np.all((a.lo==0.)&(a.hi==0.)) or np.all((b.lo==0.)&(b.hi==0.)):
        return point(np.zeros(np.broadcast_shapes(a.lo.shape,b.lo.shape)))
    if np.all((a.lo==1.)&(a.hi==1.)):return _broadcast(b,a,b)
    if np.all((b.lo==1.)&(b.hi==1.)):return _broadcast(a,a,b)
    values=np.stack(np.broadcast_arrays(*[_op(np.multiply,x,y) for x in (a.lo,a.hi) for y in (b.lo,b.hi)]))
    lo=_next(values.min(axis=0),-np.inf);hi=_next(values.max(axis=0),np.inf)
    nonnegative=((a.lo>=0.)&(b.lo>=0.))|((a.hi<=0.)&(b.hi<=0.))
    return Interval(np.where(nonnegative,np.maximum(lo,0.),lo),hi)


def div(a,b):
    a,b=point(a),point(b)
    if np.any((b.lo<=0.)&(b.hi>=0.)):raise ZeroDivisionError('interval denominator contains zero')
    if np.all((b.lo==1.)&(b.hi==1.)):return _broadcast(a,a,b)
    if np.all((a.lo==a.hi)&(b.lo==b.hi)&(a.lo==b.lo)):
        return point(np.ones(np.broadcast_shapes(a.lo.shape,b.lo.shape)))
    values=np.stack(np.broadcast_arrays(*[_op(np.divide,x,y) for x in (a.lo,a.hi) for y in (b.lo,b.hi)]))
    lo=_next(values.min(axis=0),-np.inf);hi=_next(values.max(axis=0),np.inf)
    nonnegative=((a.lo>=0.)&(b.lo>0.))|((a.hi<=0.)&(b.hi<0.))
    return Interval(np.where(nonnegative,np.maximum(lo,0.),lo),hi)


def square(a):
    a=point(a)
    lower=np.where(a.lo>0.,a.lo,np.where(a.hi<0.,a.hi,0.))
    upper=np.maximum(np.abs(a.lo),np.abs(a.hi))
    lo=np.maximum(0.,_next(_op(np.multiply,lower,lower),-np.inf))
    hi=_next(_op(np.multiply,upper,upper),np.inf)
    zero=(a.lo==0.)&(a.hi==0.)
    return Interval(np.where(zero,0.,lo),np.where(zero,0.,hi))


def _atanh_series(s):
    s=point(s)
    if np.any(s.lo<0.) or np.any(s.hi>=1.):raise ValueError('atanh series domain')
    q=mul(s,s);power=s;total=point(np.zeros_like(s.lo))
    for odd in range(1,34,2):
        total=add(total,div(power,float(odd)))
        power=mul(power,q)
    total=mul(2.,total)
    remainder=div(mul(2.,power),mul(35.,sub(1.,q)))
    return Interval(np.maximum(total.lo,0.),add(total,Interval(np.zeros_like(remainder.lo),remainder.hi)).hi)


def _positive(x):
    a=np.asarray(x,dtype=np.float64)
    if not np.isfinite(a).all() or np.any(a<=0.):raise ValueError('positive finite binary64 inputs required')
    return a


def log_point(x):
    x=_positive(x)
    m,k=np.frexp(x);m=np.ldexp(m,1);k=k-1
    numerator=sub(m,1.);numerator=Interval(np.maximum(numerator.lo,0.),numerator.hi)
    s=div(numerator,add(m,1.))
    mantissa=_atanh_series(s)
    mantissa=Interval(np.where(m==1.,0.,mantissa.lo),np.where(m==1.,0.,mantissa.hi))
    result=add(mantissa,mul(k.astype(np.float64),LN2))
    return Interval(np.where(x==1.,0.,result.lo),np.where(x==1.,0.,result.hi))


def log_interval(x):
    x=point(x)
    if np.any(x.lo<=0.):raise ValueError('positive logarithm interval required')
    return Interval(log_point(x.lo).lo,log_point(x.hi).hi)


def log_ratio(a,b):
    a,b=np.broadcast_arrays(_positive(a),_positive(b))
    ma,ka=np.frexp(a);mb,kb=np.frexp(b)
    ratio=div(np.ldexp(ma,1),np.ldexp(mb,1))
    result=add(log_interval(ratio),mul((ka-kb).astype(np.float64),LN2))
    equal=a==b
    return Interval(np.where(equal,0.,result.lo),np.where(equal,0.,result.hi))


def log_square(close,open):
    return square(log_ratio(close,open))


def qlike(y,f):
    y,f=np.broadcast_arrays(_positive(y),_positive(f))
    if np.all(y==f):return point(np.zeros_like(y))
    value=sub(sub(div(y,f),1.),log_ratio(y,f))
    if np.any(value.hi<0.):raise ArithmeticError('QLIKE interval contradicts nonnegativity')
    equal=y==f
    return Interval(np.where(equal,0.,np.maximum(value.lo,0.)),np.where(equal,0.,value.hi))


def sum_columns(values):
    values=point(values)
    if values.lo.ndim!=2 or len(values.lo)>252:raise ValueError('expected zero to252 rows by columns')
    result=point(np.zeros(values.lo.shape[1]))
    for i in range(len(values.lo)):result=add(result,Interval(values.lo[i],values.hi[i]))
    return result


def minimum(values,axis=-1):
    values=point(values)
    if values.lo.shape[axis]==0:raise ValueError('empty minimum')
    return Interval(values.lo.min(axis=axis),values.hi.min(axis=axis))


check_environment()
LN2=_atanh_series(div(1.,3.))
