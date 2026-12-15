"""K785. Exact attribution of mixed centered products."""
from fractions import Fraction
import numpy as np
from .queue759 import UNIT as U

PARTS='FLGAJ'


def precision(old,current):
    if min(old.min(),current.min())<=0:
        raise ValueError('invalid issue')
    f=[Fraction(float(x)) for x in old]
    p=[a/Fraction(float(b)) for a,b in zip(f,current)]
    return f,p,sum(p)/len(f)


def decompose(y,op,b):
    f,p,m=op
    out=[]
    for i,value in enumerate(y):
        w=Fraction(float(value))/f[i]
        l=round(U*(w-1))
        g=round(U*w*(m-1))
        j=int(b[i])-l-g
        if abs(2*(j-U*w*(p[i]-m)))>3:
            raise ValueError('scale')
        out.append([int(b[i]),l,g,l+g,j])
    return np.array(out,object)


def project(x,y):
    # Keeping all receiving coordinates permits exact aggregation over names.
    u=x[...,None]
    s=u.sum(axis=-2,keepdims=True)
    return np.stack(((s-u)*y,(x.shape[-1]*u-s)*y),axis=-1)


def aggregate(a,b,d,t):
    n=len(d)
    if len(set(d))!=n or len(set(t))!=n or not np.all(d<t):
        raise ValueError('bad times')
    # Matrix-free bilinear sums, order [issuer, part, channel].
    rows=project(a,b)
    total=rows.sum(axis=0)
    x,y=a.sum(axis=0),b.sum(axis=0)
    allpairs=n*total-project(x,y)
    incident=n*rows+total-project(a,y)-project(x,b)
    assert np.array_equal(incident.sum(axis=0),2*allpairs)
    bydate={}
    for i,(l,r) in enumerate(zip(d,t)):
        bydate.setdefault(l,[]).append(i)
        bydate.setdefault(r,[]).append(i)
    for indices in bydate.values():
        if len(indices)==2:
            i,j=indices
            pair=project(a[i]-a[j],b[i]-b[j])
            incident[i]-=pair
            incident[j]-=pair
    twice=incident.sum(axis=0)
    assert not (twice%2).any()
    apart=twice//2
    pairs=n*(n-1)//2
    touch=sum(len(z)==2 for z in bydate.values())
    k=pairs-touch
    deg=[n-1-(len(bydate[l])-1)-(len(bydate[r])-1) for l,r in zip(d,t)]
    value=apart.sum(axis=0)
    bad=np.zeros(value.shape,int)
    low=k
    for indices in bydate.values():
        # Removed edges incident on the same date can never be disjoint.
        left=k-sum(deg[i] for i in indices)
        assert left>=0
        low=min(low,left)
        remain=value-incident[indices].sum(axis=(0,1))
        bad+=(remain*value<=0) if left else 1
    return allpairs,apart,pairs,touch,len(bydate),low,bad


def compute(a,b,d,t,names):
    z,w,k,common,days,low,bad=aggregate(a,b,d,t)
    for h in (w,z):
        assert np.array_equal(h[:,1]+h[:,2],h[:,3])
        assert np.array_equal(h[:,3]+h[:,4],h[:,0])
    rows=[]
    detail=[]
    for j,key in enumerate(PARTS):
        for i,col in enumerate('XI'):
            v=w[:,j,i].sum()
            total=z[:,j,i].sum()
            sign=int(v>0)-int(v<0) if not bad[j,i] else 0
            rows.append(dict(channel=col,part=key,n=len(d),k_all=k,k_touch=common,
                k_apart=k-common,all=total,touch=total-v,apart=v,days=days,
                bad=bad[j,i],min_k=low,Z=sign))
        for name,(u,v) in zip(names,w[:,j]):
            detail.append(dict(part=key,ticker=name,X=u,I=v))
    return rows,detail
