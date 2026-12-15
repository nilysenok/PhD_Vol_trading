"""K789. Equal measurement-error exposure for non-overlapping intraday contrasts."""
from math import cos,sqrt
from mpmath import mp
import numpy as np
from .queue759 import BROKEN,even
from .queue762 import NA,price_grid,prior
from . import bv558 as a,parts522 as q

NAMES=['v'+str(j) for j in range(27)]
KEYS='xdm'
POS=[3,4,5]
UNIT=10**9
A=(1,2,3,2,1,0,0,0,1)
B=(1,0,1,2,1,2,2,2,1)
C=(1,2,1,0,1,2,2,2,1)
STAR=(-1,)+B[1:]
CTX=mp.clone()
CTX.dps=58


def sums(v):
    return [sum(x*y for x,y in zip(w,v)) for w in (A,B,C,STAR)]


def values(c,t,x,y,z):
    direct=[c(t*(i-j)) for i,j in zip(x,y)]
    mirror=[c(t*(i-j)) for i,j in zip(x,z)]
    single=lambda i:(c(t*x[i])+c(t*y[i]))/2
    return (direct[0]-direct[3],direct[0]-direct[1],mirror[0]-mirror[3],
            direct[1]-direct[2],mirror[1]-mirror[2],single(0)-single(3))


def paired(r,u,L,Q,force=False):
    x,y,z=sums(r),sums(u),sums(u[::-1])
    t=sqrt(55/(2*L))
    v=[b*UNIT for b in values(cos,t,x,y,z)]
    if force or max(map(abs,x+y+z))*t>50 or any(abs(w-round(w))>=.499 for w in v):
        t=CTX.sqrt(CTX.mpf(55)/(2*L))
        arr=[int(CTX.nint(b*UNIT)) for b in values(CTX.cos,t,x,y,z)]
    else:
        arr=list(map(round,v))
    m=sum(i*i for i in r)
    n=sum(i*i for i in u)
    assert m+n<=Q
    return [1]+arr+[even(w*UNIT,Q or 1) for w in (m+n,n-m)]


def measure(grid,L,Q):
    parts=[grid[i:i+9] for i in (0,10,31,41)]
    full=[NA not in a for a in parts]
    pairs=[]
    for i in range(2):
        ok=L>0 and full[i] and full[3-i]
        pairs.append(paired(parts[i],parts[3-i],L,Q) if ok else [0]*9)
    n=sum(x[0] for x in pairs)
    def avg(j,k=0):
        return even(sum(x[j]-(x[k] if k else 0) for x in pairs),n or 1)
    return [int(L>0),sum(full),n,avg(1),avg(2,1),avg(3,1)]+pairs[0]+pairs[1]+[avg(i) for i in (4,5,6)]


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
        history=prior(d,mass,name)
        for t,i,loc,L,Q,y in zip(d,ix,g.index,history,mass,g.rv):
            assert (Q>0)==(y>0)
            z[loc]=measure(grid[i].tolist(),0 if t==BROKEN else L,Q)
    return z


def query(panel,rows,s):
    out=np.zeros((len(s),17,len(NAMES)),dtype='<i8')
    for j,(name,g) in enumerate(panel.groupby('ticker',sort=True)):
        d=g.date.to_numpy('datetime64[D]')
        idx=d.searchsorted(s)-1
        keep=idx>=0
        assert (d[idx[keep]]<s[keep]).all()
        out[keep,j]=rows[g.index[idx[keep]]]
    return out
