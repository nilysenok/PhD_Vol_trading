"""Independent native3KGE/point-h/source-update geometry; supplied arrays only."""
from decimal import Decimal
from fractions import Fraction
from collections import Counter
from math import fsum
import numpy as np


def ratio_identity(v1,v2):
    if not all(isinstance(v,Decimal) and v.is_finite() and v>0 for v in (v1,v2)):
        raise ValueError('EXACT_POSITIVE_DECIMAL_PAIR_REQUIRED')
    r=Fraction(v2)/Fraction(v1)
    return r.numerator,r.denominator


def eligibility(index,observation_dates,v1,v2):
    index=np.asarray(index,int)
    assert index.ndim==1 and len(index)==len(observation_dates)==len(v1)==len(v2)
    assert ((index>=0)&(index<17)).all()
    assert not np.isnat(np.asarray(observation_dates,dtype='datetime64[D]')).any()
    count=np.bincount(index,minlength=17);dates=np.zeros(17,int);ratios=np.zeros(17,int)
    identities=[ratio_identity(a,b) for a,b in zip(v1,v2)]
    for i in range(17):
        rows=np.flatnonzero(index==i)
        dates[i]=len({str(observation_dates[j]) for j in rows})
        ratios[i]=len({identities[j] for j in rows})
    active=np.flatnonzero((count>=22)&(dates>=22)&(ratios>=11))
    return dict(counts=count,distinct_dates=dates,distinct_ratios=ratios,active=active)


def measure(index,origin,active):
    assert len(set(zip(map(str,origin),map(int,index))))==len(index)
    count=Counter(map(int,index));take=np.array([j for j,i in enumerate(index) if i in active],int)
    D=len({str(origin[j]) for j in take})
    weights=np.array([D/(17*count[int(index[j])]) for j in take])
    common={s:fsum(w for j,w in zip(take,weights) if str(origin[j])==s) for s in {str(origin[j]) for j in take}}
    return take,weights,D,common


def private_design(index,z,active):
    z=np.asarray(z,float);assert z.shape==(len(index),3) and np.isfinite(z).all()
    out=np.zeros((len(index),3*len(active)));local={int(i):j for j,i in enumerate(active)}
    for t,i in enumerate(index):
        if int(i) in local:out[t,3*local[int(i)]:3*local[int(i)]+3]=z[t]
    return out


def query_mask(active,index,z,legacy_valid,common_ready):
    active=set(map(int,active));z=np.asarray(z,float)
    ready=np.asarray(common_ready,bool).copy()
    for j,i in enumerate(index):
        if int(i) in active:ready[j]&=bool(legacy_valid[j]) and np.isfinite(z[j]).all()
    return ready


def point_targets(personal_dates,origins,h,end,native=False):
    assert h in (1,5,22)
    output=np.full((len(origins),17),np.datetime64('NaT','D'))
    for i,axis in enumerate(personal_dates):
        axis=axis[axis<=end];position=np.searchsorted(axis,origins,side='right')+h-1
        valid=position<len(axis)
        if native:valid &= np.isin(origins,axis)
        output[valid,i]=axis[position[valid]]
    return output


def exact_common_weights(index,origin,active):
    """Quantile CDF uses the declared rational measure, not rounded float w."""
    take,w,D,common=measure(index,origin,active)
    count=Counter(map(int,index));output={}
    for j in take:
        key=str(origin[j]);output[key]=output.get(key,Fraction(0))+Fraction(D,17*count[int(index[j])])
    return output
