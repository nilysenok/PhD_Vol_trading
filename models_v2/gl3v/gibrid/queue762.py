"""K765. Local time reversal at observed zeros on either side."""
from fractions import Fraction as F
import numpy as np
import pandas as pd
from .queue759 import UNIT,BROKEN,even
from . import bv558 as a,parts522 as q

NAMES='n z n2 n3 n4 few flat nc e2 e3 e4 ec x v c t ax av ac xc vc'.split()
KEYS='xvc'
NA=-2**63


def bars(name,end):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('scope')
    return q.read(name,end)


def price_grid(frame):
    t=frame.timestamp
    if t.empty or t.hasnans or not t.is_monotonic_increasing or t.duplicated().any():
        raise ValueError('time')
    price=frame.close.to_numpy(dtype=np.float64)
    if not np.isfinite(price).all() or not np.all(price>0):
        raise ValueError('close')
    r=np.rint(1.e10*np.log(price[1:]/price[:-1])).astype('i8')
    if not np.array_equal(r==0,price[1:]==price[:-1]):
        raise ValueError('zero')
    dates,index=np.unique(t.to_numpy('datetime64[D]'),return_inverse=True)
    minute=((t-t.dt.normalize())/pd.Timedelta(minutes=1)).to_numpy()
    choose=(minute>=600)&(minute<=1100)
    if (minute[choose]%10).any():
        raise ValueError('grid')
    daily=[0]*len(dates)
    for i,x in zip(index[1:].tolist(),r.tolist()):
        daily[i]+=x*x
    valid=choose[1:]&choose[:-1]&(index[1:]==index[:-1])&(np.diff(minute)==10)
    grid=np.full((len(dates),50),NA,dtype='<i8')
    grid[index[1:][valid],((minute[1:][valid]-610)/10).astype(int)]=r[valid]
    return dates,grid,daily


def runs(grid):
    start=-1
    for j,value in enumerate(grid):
        if value in [0,NA]:
            if start>=0 and value==0 and j-start>=2:
                yield start,j
            start=j+1 if value==0 else -1


def local(r):
    m=len(r)
    e=sum(x*x for x in r)
    x=F(sum((2*j-m+1)*v*v for j,v in enumerate(r)),(m-1)*e)
    pre=ab=area=0
    for t in r:
        area+=pre*abs(t)-ab*t
        pre+=t
        ab+=abs(t)
    v=F(area,ab*ab)
    return e,x,v


def invariant(r):
    pairs=[u*v for u,v in zip(r,r[1:])]
    return (sum(r),sum(x*x for x in r if x>0),sum(x*x for x in r if x<0),
            sum(pairs),sum(map(abs,pairs)))


def peer_time(r,g):
    m=len(g)
    a=[t*t for t in r]
    l=[2*j-m+1 for j in range(m)]
    diff=[u-v for u,v in zip(a,a[::-1])]
    ll=sum(j*j for j in l)
    dot=lambda x,y:sum(u*v for u,v in zip(x,y))
    return F(dot(diff,g)*ll-dot(l,g)*dot(diff,l),sum(a)*sum(g)*ll)


def donors(others,start,end):
    arrays=[]
    for grid,norm in others:
        values=grid[start:end]
        if norm>0 and NA not in values:
            arrays.append([even(220000*t*t,norm) for t in values])
    n=len(arrays)
    if n<9:
        return None
    return [v[(n-1)//2]+v[n//2] for v in map(sorted,zip(*arrays))]


def measure(grid,total,others):
    fields=[len(grid)-grid.count(NA),grid.count(0)]+[0]*6
    cols=[F(0)]*13
    for i,j in runs(grid):
        m=j-i
        r=grid[i:j]
        e,x,v=local(r)
        assert grid[i-1]==grid[j]==0 and 0<e<=total
        assert invariant(r)==invariant(r[::-1]) and local(r[::-1])==(e,-x,-v)
        group=min(m-2,2)
        fields[2+group]+=1
        cols[group]+=e
        for index,t in [(4,x),(5,v),(7,(m-1)*x),(8,abs(x)),(9,abs(v))]:
            cols[index]+=t*e
        if m>=4:
            g=donors(others,i,j)
            if g is None:
                fields[5]+=1
            elif not any(g):
                fields[6]+=1
            else:
                fields[7]+=1
                c=peer_time(r,g)
                assert peer_time(r[::-1],g)==-c
                for index,t in [(3,1),(6,c),(10,abs(c)),(11,x),(12,v)]:
                    cols[index]+=t*e
    assert fields[4]==sum(fields[5:8]) and sum(cols[:3])<=total
    return fields+[round(v*UNIT/total) if total else 0 for v in cols]


def prior(d,q,name):
    f=[0]*len(q)
    for j in range(22,len(q)):
        if name!='IRAO' or BROKEN not in d[j-22:j]:
            f[j]=sum(q[j-22:j])
    return f


def records(panel,inputs):
    days={}
    positions=[]
    for name,g in panel.groupby('ticker',sort=True):
        frame=inputs[name]
        ref=g.set_index('date')
        own=a.rebuild(frame)
        if not ref.index.equals(own.index) or q.different(own.rv,ref.rv).any():
            raise ValueError('RV')
        dates,z,totals=price_grid(frame)
        d=ref.index.to_numpy('datetime64[D]')
        fv=prior(d,np.rint(g.rv.to_numpy()*1.e12).astype('i8').tolist(),name)
        ix=dates.searchsorted(d)
        assert np.array_equal(dates[ix],d)
        for t,k,f in zip(d,ix,fv):
            days.setdefault(t,{})[name]=(z[k].tolist(),f,totals[k])
            positions.append((t,name))
    rows=[]
    for t,name in positions:
        if t==BROKEN:
            rows.append([0]*21)
            continue
        grid,_,total=days[t][name]
        rows.append(measure(grid,total,[(a,b) for i,(a,b,_) in days[t].items() if i!=name]))
    return np.array(rows,dtype='<i8')


def query(panel,rows,s):
    out=np.zeros((len(s),17,len(NAMES)),dtype='<i8')
    for j,(name,g) in enumerate(panel.groupby('ticker',sort=True)):
        d=g.date.to_numpy('datetime64[D]')
        idx=d.searchsorted(s)-1
        keep=idx>=0
        assert (d[idx[keep]]<s[keep]).all()
        out[keep,j]=rows[g.index[idx[keep]]]
    return out
