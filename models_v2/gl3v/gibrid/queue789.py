"""K792. Exact exchange of adjacent increments at a fixed diagonal."""
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
from .queue759 import BROKEN,even
from .queue762 import NA,price_grid,prior
from . import bv558 as a,parts522 as q

U=10**9
HALF=F(1,2)
MATCH=[(k,v) for k in 'VDM' for v in ('ZH' if k=='V' else 'ZHV')]


def measure(grid,total,L):
    if not L:
        return [0]*4
    pairs=[x*y for x,y in zip(grid,grid[1:]) if x!=NA and y!=NA]
    c=2*sum(pairs)
    assert abs(c)<=2*total
    R=even(22*U*total,L)
    C=even(22*U*c,L)
    assert abs(C)<=2*R+1
    return [1,len(pairs),R,C]


def records(panel,inputs):
    z=np.zeros((len(panel),4),dtype='<i8')
    for name,g in panel.groupby('ticker',sort=True):
        frame=inputs[name]
        ref=g.set_index('date')
        own=a.rebuild(frame)
        if not ref.index.equals(own.index) or q.different(own.rv,ref.rv).any():
            raise ValueError('RV')
        dates,grid,daily=price_grid(frame)
        d=ref.index.to_numpy('datetime64[D]')
        ix=dates.searchsorted(d)
        assert np.array_equal(dates[ix],d)
        mass=[daily[i] for i in ix]
        history=prior(d,mass,name)
        for t,i,loc,L,Q,y in zip(d,ix,g.index,history,mass,g.rv):
            assert (Q>0)==(y>0)
            z[loc]=measure(grid[i].tolist(),Q,0 if t==BROKEN else L)
    return z


def stats(x):
    R=[v for _,v,c in x]
    C=[c for _,v,c in x]
    return (len(x),sum(R),sum(C),sum(i*i for i in R),
            sum(i*j for i,j in zip(R,C)),sum(i*i for i in C))


def moments(s):
    n,r,c,e,b,t=s
    return n*e-r*r,n*b-r*c,n*t-c*c


def within(x):
    groups=defaultdict(list)
    for row in x:
        groups[row[0]].append(row)
    u=v=F()
    for part in groups.values():
        _,N,T=moments(stats(part))
        u+=F(N,len(part))
        v+=F(T,len(part))
    return u,v


def project(N,T):
    return min(HALF,max(-HALF,F(-N,T))) if T else F()


def fit(x):
    n=len(x)
    s=stats(x)
    E,N,T=moments(s)
    W,J=within(x)
    if n<22:
        choices=[F()]
        V=D=M=F()
    else:
        V=project(N,T)
        M=project(W,J)
        choices=[V]
        for _,r,c in x:
            row=(1,r,c,r*r,r*c,c*c)
            choices.append(project(*moments([i-j for i,j in zip(s,row)])[1:]))
        D=max(F(),min(choices))+min(F(),max(choices))
        assert all(D==0 or (v*D>0 and abs(v)>=abs(D)) for v in choices)
        assert M*(2*W+M*J)<=0
        assert V*(2*N+V*T)<=0
    return dict(Z=F(),H=HALF,V=V,D=D,M=M),dict(
        low=float(min(choices)),high=float(max(choices)),pos=sum(x>0 for x in choices),
        neg=sum(x<0 for x in choices)),T>0 and J>0 and n>=22


def variance(s,w):
    w=F(w)
    if not s[0]:
        return F()
    E,N,T=moments(s)
    return (E+2*w*N+w*w*T)/(s[0]*U)**2


def split(x,d,start,end):
    active=x[:,0]>0
    def part(mask):
        return x[active&mask,1:].tolist()
    train=part(d<start)
    test=part((d>=start)&(d<=end))
    return train,test
