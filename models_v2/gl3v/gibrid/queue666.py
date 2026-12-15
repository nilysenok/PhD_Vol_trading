"""Incomplete breadth. K669, measurements only."""
from collections import defaultdict, Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb
import numpy as np


@lru_cache(maxsize=153)
def chance(k,u):
    k,u=int(k),int(u)
    if k<0 or u<0 or k+u>16:
        raise ValueError('vote counts')
    a,b=1+k,1+16-u-k
    p=F(a,a+b)
    tail=range(max(0,8-k),u+1)
    v=sum((F(comb(a+r-1,r)*comb(b+u-r-1,u-r),comb(a+b+u-1,u)) for r in tail),F())
    w=sum((comb(u,r)*p**r*(1-p)**(u-r) for r in tail),F())
    if k>=8 or k+u<8:
        assert v==w==int(k>=8)
    return v,w


def votes(x):
    if x.ndim!=2 or x.shape[1]!=17 or not np.isin(x,[-1,0,1]).all():
        raise ValueError('invalid vote')
    K=(x==1).sum(axis=1)
    M=(x<0).sum(axis=1)
    k=K[:,None]-(x==1)
    u=M[:,None]-(x<0)
    low=k>=8
    high=k+u>=8
    C=np.broadcast_to(M[:,None]==0,x.shape)
    V=x>=0
    S=V&(low==high)
    assert not (C&~S).any()
    v,w=np.zeros((2,*x.shape))
    for j,l in zip(*np.where(V&~S)):
        v[j,l],w[j,l]=chance(k[j,l],u[j,l])
    lo=((x==0)&low).sum(axis=1)
    hi=((x!=1)&high).sum(axis=1)
    joint_lo=np.where(K>=8,17-K-M,0)
    joint_hi=np.where(K+M>=8,17-np.maximum(K,8),0)
    if ((lo>joint_lo)|(joint_lo>joint_hi)|(joint_hi>hi)).any():
        raise ValueError('invalid bounds')
    return dict(C=C,S=S,V=V,U=np.ones_like(V),v_sum=v,w_sum=w,diff_sum=abs(v-w)),dict(
        missing=M>0,lo=lo,hi=hi,joint_lo=joint_lo,joint_hi=joint_hi,
        tighter=(joint_lo>lo)|(joint_hi<hi))


def synthetic():
    freq=Counter()
    for z in range(1<<16):
        a,b=bin(z&255).count('1'),bin(z>>8).count('1')
        freq[a,b]+=1
    summary,cells=[],[]
    for design in ('fixed','visible','hidden'):
        groups=defaultdict(Counter)
        for (a,b),count in freq.items():
            hide={'fixed':True,'visible':a>=4,'hidden':b>=4}[design]
            cell=(8,a) if hide else (16,a+b)
            groups[cell][int(a+b>=8)]+=F(count,17*comb(16,a+b))
        totals=Counter()
        gaps=[]
        for (seen,k),mass in sorted(groups.items()):
            v,w=chance(k,16-seen)
            n=mass[0]+mass[1]
            truth=mass[1]/n
            gaps.append(abs(truth-v))
            cells.append(dict(design=design,seen=seen,k=k,mass=float(n),
                              truth=float(truth),v=float(v),w=float(w)))
            for y in (0,1):
                for key,val in dict(mass=1,truth=y,v=v,w=w,brier_v=(v-y)**2,brier_w=(w-y)**2).items():
                    totals[key]+=mass[y]*val
        assert totals['mass']==1 and (max(gaps)>0)==(design=='hidden')
        summary.append(dict(design=design,**{k:float(v) for k,v in totals.items()},max_gap=float(max(gaps))))
    return summary,cells


def coverage(values,names):
    for i,name in enumerate([*names,'ALL']):
        sl=slice(None) if i==17 else slice(i,i+1)
        result={k:a[:,sl].sum() for k,a in values.items()}
        for k in 'CSVU':
            result[k+'_days']=values[k][:,sl].any(axis=1).sum()
        yield dict(ticker=name,**result)
