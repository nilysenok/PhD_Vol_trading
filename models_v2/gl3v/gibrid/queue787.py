"""K790. Conditional sign projections on the observed intraday grid."""
import math
from mpmath import mp
import numpy as np
from .queue759 import BROKEN,even
from .queue762 import NA,price_grid
from .queue786 import query,UNIT,NAMES
from . import bv558 as a,parts522 as q

KEYS='fps'
POS=[24,25,26]
CTX=mp.clone()
CTX.dps=55


def sphere(n,e):
    if n==0:
        assert e==0
        return 1
    term=total=1
    for m in range(1,36):
        term=term*(-n*e)/(2*m*(n+2*m-2))
        total+=term
    return total


def pairs(gs):
    a=b=t=0
    for g in gs:
        v=sum(g)
        a+=(v*v-sum(k*k for k in g))/2
        b+=t*v
        t+=v
    return a,b


def estimates(groups,energy,precise=False):
    f=CTX if precise else math
    scale=f.sqrt(energy)
    x=[[w/scale for w in row] for row in groups]
    seq=sum(x,[])
    totals=list(map(sum,x))
    A=math.prod(map(f.cos,seq))
    B=math.prod(map(f.cos,totals))
    C=f.cos(sum(totals))
    D=math.prod(sphere(len(row),sum(k*k for k in row)) for row in x)
    L=sum(w**4 for w in seq)
    u=[list(map(f.tan,row)) for row in x]
    p,s=pairs(u)
    p2,s2=-A*p,-A*s
    aa,bb=pairs([[k*k for k in row] for row in u])
    w=[math.prod(f.cos(2*k) for k in row) for row in x]
    W=math.prod((1+g)/2 for g in w)
    T=(1+math.prod(w))/2
    rp,rs=W-A*A*(1+aa),T-W-A*A*bb
    assert min(rp,rs)>=-1.e-11 and A<f.exp(-.5)
    F,P,S=A-D,B-A-p2,C-B-s2
    assert abs(F+P+S+p2+s2-C+D)<=1.e-11
    return [A,B,C,D,L,p2,s2,max(0,rp),max(0,rs),F,P,S]


def measure(grid,total):
    groups=[[] for _ in range(4)]
    for j,k in enumerate(grid):
        if k!=NA:
            groups[4*j//50].append(int(k))
    e=[sum(v*v for v in x) for x in groups]
    energy=sum(e)
    assert energy<=total
    live=int(sum(v>0 for v in e)>=2)
    result=[live,sum(map(len,groups)),even(energy*UNIT,total or 1)]
    for row,v in zip(groups,e):
        result.extend((len(row),row.count(0),even(v*UNIT,energy or 1)))
    if not live:
        return result+[0]*12
    fields=[v*UNIT for v in estimates(groups,energy)]
    if any(abs(v-round(v))>=.499 for v in fields):
        return result+[int(CTX.nint(v*UNIT)) for v in estimates(groups,energy,True)]
    return result+list(map(round,fields))


def records(panel,inputs):
    z=np.zeros((len(panel),len(NAMES)),dtype='<i8')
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
        for t,i,loc,Q,y in zip(d,ix,g.index,mass,g.rv):
            assert (Q>0)==(y>0)
            if t!=BROKEN:
                z[loc]=measure(grid[i].tolist(),Q)
    return z
