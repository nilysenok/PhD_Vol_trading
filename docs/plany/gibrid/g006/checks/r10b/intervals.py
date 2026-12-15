"""Synthetic-only prototype: exact-integer QLIKE enclosures, no libm logarithm.

Inputs are explicitly fixed positive finite binary64 values. The routine neither
opens files nor authorizes R10B inputs. All arithmetic after IEEE bit decoding is
integer directed fixed-point arithmetic. Output endpoints are integers / 2**q.
"""
from functools import lru_cache
from fractions import Fraction
import numpy as np


def ceildiv(a,b):
    return -((-a)//b)


def floor_fraction(x,scale):
    return (x.numerator*scale)//x.denominator


def ceil_fraction(x,scale):
    return ceildiv(x.numerator*scale,x.denominator)


@lru_cache(None)
def constants(work):
    assert isinstance(work,int) and work>=64
    P=1<<work;terms=1
    # Uniform atanh remainder for 0<=t<=1/3 is <= 2**(-work-8).
    while (9<<(work+8)) > 4*(2*terms+1)*3**(2*terms+1):terms+=1
    coefficients=[(P//(2*j+1),ceildiv(P,2*j+1)) for j in range(terms)]
    a=Fraction(1,3)
    partial=2*sum((a**(2*j+1)/ (2*j+1) for j in range(terms)),Fraction(0))
    tail=Fraction(9,4*(2*terms+1)*3**(2*terms+1))
    ln2=(floor_fraction(partial,P),ceil_fraction(partial+tail,P))
    tail_upper=ceil_fraction(tail,P)
    return P,terms,coefficients,ln2,tail_upper


def decode_binary64(value):
    a=np.asarray(value)
    if a.dtype!=np.dtype('float64'):raise TypeError('Fix representation explicitly to binary64 first')
    if not np.isfinite(a).all() or not (a>0).all():raise ValueError('Positive finite binary64 required')
    bits=a.view(np.uint64);shape=a.shape;b=bits.reshape(-1)
    exponent=((b>>52)&2047).astype(np.int64);fraction=b&((1<<52)-1)
    mantissa=np.where(exponent>0,fraction|(1<<52),fraction).astype(object)
    power=exponent-1023-52
    for i in np.flatnonzero(exponent==0):
        n=int(mantissa[i]);shift=53-n.bit_length()
        mantissa[i]=n<<shift;power[i]=-1074-shift
    assert all(type(v) is int for v in mantissa)
    return mantissa.reshape(shape),power.reshape(shape)


def log_unit_interval(num,den,work):
    """Bounds log(num/den), den<=num<2den; all arrays hold exact ints."""
    P,terms,coeff,_,tail=constants(work)
    assert np.all(num>=den) and np.all(num<2*den)
    a=num-den;b=num+den
    tlo=(a<<work)//b;thi=ceildiv(a<<work,b)
    t2lo=(tlo*tlo)>>work;t2hi=(thi*thi+P-1)>>work
    lo=np.full(num.shape,coeff[-1][0],dtype=object)
    hi=np.full(num.shape,coeff[-1][1],dtype=object)
    for c0,c1 in reversed(coeff[:-1]):
        lo=c0+((t2lo*lo)>>work)
        hi=c1+((t2hi*hi+P-1)>>work)
    lo=(2*tlo*lo)>>work
    hi=((2*thi*hi+P-1)>>work)+tail
    exact=(a==0);lo[exact]=0;hi[exact]=0
    assert np.all(lo<=hi)
    return lo,hi


def qlike_bounds(y,f,*,work=128,q=96):
    """Certified floor/ceil bounds for y/f-1-log(y/f), including near one.

    This is an independent enclosure, not a certificate that narrower foreign
    endpoints enclose the truth. A claimed foreign interval can be certified by
    containment of these independently established endpoints; mere overlap is
    explicitly insufficient. Raise work/q when endpoint verification is unresolved.
    """
    assert isinstance(q,int) and 0<=q<=work
    y,f=np.broadcast_arrays(np.asarray(y),np.asarray(f))
    my,ey=decode_binary64(y);mf,ef=decode_binary64(f)
    shape=y.shape;my=my.reshape(-1);mf=mf.reshape(-1);delta=(ey-ef).reshape(-1)
    below=my<mf;num=np.where(below,2*my,my);den=mf
    k=(delta-below.astype(np.int64)).astype(object)
    ll,lh=log_unit_interval(num,den,work)
    P,_,_,(l2,h2),_=constants(work)
    loglo=ll+np.where(k>=0,k*l2,k*h2)
    loghi=lh+np.where(k>=0,k*h2,k*l2)
    # The ratio is never first rounded to binary64; shifts/division are exact.
    shift=delta+work;ratio_num=my.copy();ratio_den=mf.copy()
    pos=shift>=0
    ratio_num[pos]=ratio_num[pos]<<shift[pos].astype(object)
    ratio_den[~pos]=ratio_den[~pos]<<(-shift[~pos]).astype(object)
    rlo=ratio_num//ratio_den;rhi=ceildiv(ratio_num,ratio_den)
    losslo=np.maximum(0,rlo-P-loghi);losshi=rhi-P-loglo
    equal=y.reshape(-1)==f.reshape(-1);losslo[equal]=0;losshi[equal]=0
    assert np.all(losshi>=losslo)
    rescale=work-q
    lower=losslo>>rescale;upper=(losshi+(1<<rescale)-1)>>rescale
    assert np.all(lower>=0) and np.all(lower<=upper)
    return lower.reshape(shape),upper.reshape(shape)


def verify_claim(lower,upper,claimed_lower,claimed_upper):
    """No false certification from overlapping intervals; all endpoints same Q."""
    l,u,cl,cu=np.broadcast_arrays(lower,upper,claimed_lower,claimed_upper)
    assert np.all(l<=u) and np.all(cl<=cu)
    certified=(cl<=l)&(u<=cu)
    contradictory=(cu<l)|(u<cl)
    unresolved=~certified&~contradictory
    return certified,contradictory,unresolved


def certify_claim(y,f,claimed_lower,claimed_upper,*,q=96,work_sequence=(128,192,256,512)):
    """Prove/dismiss synthetic claimed Q-dyadic endpoints with finer own bounds.

    This is not a data-admission gate. Real R10B use requires its own card and
    separate authorization. Refine only unresolved cells; never treat overlap
    or exhausted precision as success. The claim grid remains fixed.
    """
    y,f=np.broadcast_arrays(np.asarray(y),np.asarray(f));shape=y.shape
    cl,cu=np.broadcast_arrays(np.asarray(claimed_lower,dtype=object),np.asarray(claimed_upper,dtype=object))
    if cl.shape!=shape:raise ValueError('Claim/input shape mismatch')
    if not all(type(v) is int for v in cl.reshape(-1)) or not all(type(v) is int for v in cu.reshape(-1)):
        raise TypeError('Claim endpoints must be exact Python integers')
    assert np.all(cl>=0) and np.all(cl<=cu)
    y=y.reshape(-1);f=f.reshape(-1);cl=cl.reshape(-1);cu=cu.reshape(-1)
    proven=np.zeros(len(y),bool);wrong=proven.copy();unresolved=np.ones(len(y),bool);stages=[]
    for work in work_sequence:
        assert work>=q+16,'Internal precision must strictly refine the claim grid'
        ix=np.flatnonzero(unresolved)
        if not len(ix):break
        internal=work-16
        l,u=qlike_bounds(y[ix],f[ix],work=work,q=internal)
        delta=internal-q;good,bad,unclear=verify_claim(l,u,cl[ix]<<delta,cu[ix]<<delta)
        proven[ix[good]]=True;wrong[ix[bad]]=True;unresolved[ix]=unclear
        stages.append(dict(work=work,internal_q=internal,checked=len(ix),proven=int(good.sum()),contradictory=int(bad.sum()),unresolved=int(unclear.sum())))
    return dict(proven=proven.reshape(shape),contradictory=wrong.reshape(shape),unresolved=unresolved.reshape(shape),stages=stages)


def log_ratio_bounds(y,f,*,work=128):
    """Signed logarithm bounds as exact integer endpoints / 2**work."""
    my,ey=decode_binary64(np.asarray(y));mf,ef=decode_binary64(np.asarray(f))
    my,mf,ey,ef=np.broadcast_arrays(my,mf,ey,ef);shape=my.shape
    my=my.reshape(-1);mf=mf.reshape(-1);delta=(ey-ef).reshape(-1)
    below=my<mf;num=np.where(below,2*my,my);k=(delta-below.astype(np.int64)).astype(object)
    lo,hi=log_unit_interval(num,mf,work);_,_,_,(l2,h2),_=constants(work)
    lo=lo+np.where(k>=0,k*l2,k*h2);hi=hi+np.where(k>=0,k*h2,k*l2)
    return lo.reshape(shape),hi.reshape(shape)
