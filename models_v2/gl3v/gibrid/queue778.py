"""K781. Exact influence accounting on synchronized realized responses."""
from collections import Counter
from fractions import Fraction
from math import fsum
import numpy as np
from .queue759 import UNIT as U,even

KEYS=('M','I','L','WM','WI','Q')
BOUND=2**63


def errors(item):
    _,_,f,s,l,h=item
    if f<=0:
        raise ValueError('nonpositive')
    r=even(h*f,U)-U
    return h-U,r,even(r*s,f),even(r*l,f)


def measures(rows):
    out=np.zeros((*rows.shape[:2],6),dtype='<i8')
    for day in np.flatnonzero((rows[:,:,0]>0).all(1)):
        a=[errors(z) for z in rows[day].tolist()]
        sums=list(map(sum,zip(*a)))
        for j,(u,r,q,l) in enumerate(a):
            values=[sums[1]-r,17*r-sums[1],17*l-sums[3],sums[0]-u,17*u-sums[0],17*q-sums[2]]
            if 42*21*max(map(abs,values))>=BOUND:
                raise OverflowError('contributions')
            out[day,j]=values
        assert not out[day][:,[1,2,4,5]].sum(0).any()
    return out


def windows(rv,rows,times):
    ix=[np.flatnonzero(np.isfinite(v)) for v in rv.T]
    complete=(rows[:,:,0]>0).all(1)
    result=np.zeros((len(times),42),dtype='<i8')
    for j,t in enumerate(times):
        for offset in (0,21):
            events=None
            for index in ix:
                n=int(index.searchsorted(t))
                end=max(0,n-offset)
                d=set(index[max(1,end-21):end].tolist())
                events=d if events is None else events&d
            keep=sorted(d+1 for d in events if complete[d])
            assert not keep or keep[-1]<=t
            result[j,offset:offset+len(keep)]=keep
    return result


def lookup(row):
    o,p=row[:21],row[21:]
    return o[o>0]-1,p[p>0]-1


def terms(values,o,p):
    return np.concatenate([values[o]*int(len(p)),-values[p]*int(len(o))])


def summary(windows,values):
    out=np.zeros((len(windows),17,6,5),dtype='<i8')
    for j,t in enumerate(windows):
        o,p=lookup(t)
        if not len(o) or not len(p):
            continue
        z=terms(values,o,p)
        out[j]=np.stack((z.sum(0),abs(z).sum(0),z.min(0),z.max(0),abs(z[:len(o)]).sum(0)),axis=-1)
    assert np.all(abs(out[...,0])<=out[...,1])
    return out


def coverage(w):
    return (w[:,:21]>0).sum(1),(w[:,21:]>0).sum(1)


def block(w):
    a,b=coverage(w)
    left,right=Counter(),Counter()
    net=Counter()
    for row in w[(a*b)>0]:
        o,p=lookup(row)
        left.update(o.tolist())
        right.update(p.tolist())
        for z in o:
            net[z]+=Fraction(1,len(o))
        for z in p:
            net[z]-=Fraction(1,len(p))
    return dict(days=len(w),active=int((a*b>0).sum()),both=int((a*b==441).sum()),
                o=a.sum(),p=b.sum(),unique=len(left+right),maximum=max((left+right).values(),default=0),
                maxo=max(left.values(),default=0),maxp=max(right.values(),default=0),
                switched=len(left&right),net=float(sum(map(abs,net.values()))))


def profile(w,obs,names):
    a,b=coverage(w)
    active=a*b>0
    weight=16*U*np.maximum(1,a*b)
    for i,name in enumerate(names):
        for j,k in enumerate(KEYS):
            x,total,lo,hi,_=obs[:,i,j].T
            peak=np.maximum(abs(lo),abs(hi))
            sign=np.sign(x)*np.sign(obs[:,i,(j+3)%6,0])
            yield dict(ticker=name,signal=k,days=len(w),active=active.sum(),pos=(x>0).sum(),
                       neg=(x<0).sum(),stablepos=((x>0)&(x>hi)).sum(),stableneg=((x<0)&(x<lo)).sum(),
                       half=((total>0)&(peak>=total-peak)).sum(),opposite=(sign<0).sum(),
                       absolute=fsum(abs(x)/weight),peak=fsum(peak/weight))
