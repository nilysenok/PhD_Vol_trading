"""K777. Orthogonal allocation of the observed daily variation."""
from collections import defaultdict
from fractions import Fraction
from mpmath import mp
import numpy as np
from .queue759 import UNIT as U,BROKEN,even
from .queue762 import NA,price_grid
from . import bv558 as a,parts522 as q

NAMES=['v'+str(j) for j in range(55)]
KEYS='abc'
POS=[52,53,54]
LCM=720720
SCALE=10**45
H=((1,1,1,1),(1,1,-1,-1),(1,-1,1,-1),(1,-1,-1,1))
CTX=mp.clone()
CTX.dps=90


def apportion(shares):
    assert min(shares)>=-CTX.mpf('1e-50') and abs(sum(shares)-1)<CTX.mpf('1e-50')
    div=[divmod(int(CTX.nint(v*(U*SCALE))),SCALE) for v in shares]
    vals=[n for n,_ in div]
    left=U-sum(vals)
    assert 0<=left<len(vals)
    for k in sorted(range(len(vals)),key=lambda i:-div[i][1])[:left]:
        vals[k]+=1
    assert min(vals)>=0 and sum(vals)==U
    return vals


def contrasts(x):
    return [(sum(v*w for v,w in zip(x,h))/2)**2 for h in H]


def measure(key,grid,total,markets):
    if not total:
        return [0]*55
    rows=[[] for _ in range(4)]
    for j,(r,(value,donors)) in enumerate(zip(grid,markets)):
        if r==NA:
            continue
        others=donors-{key}
        if len(others)>=9:
            num=LCM*(value-r)
            assert num%len(others)==0
            rows[4*j//50].append((j,r,num//len(others),others))
    cols=[]
    a4=[]
    V=P=R=0
    S=D=Fraction(0)
    good=True
    for part in rows:
        rr=sum(r*r for _,r,_,_ in part)
        v=sum(m*m for _,_,m,_ in part)
        p=sum(m*r for _,r,m,_ in part)
        d=sum((m*r)**2 for _,r,m,_ in part)
        assert p*p<=v*rr and d<=v*rr
        good=good and v>0
        changes=sum(y[0]==x[0]+1 and y[3]!=x[3] for x,y in zip(part,part[1:]))
        cols.extend((len(part),sum(r==0 for _,r,_,_ in part),sum(m!=0 for _,_,m,_ in part),
            sum(len(t) for _,_,_,t in part),changes,(p>0)-(p<0),even(rr*U,total),
            even(p*p*U,(v or 1)*total),even(d*U,(v or 1)*total),even(v*U,v+LCM**2*total)))
        V+=v
        P+=p
        R+=rr
        S+=Fraction(p*p,v or 1)
        D+=Fraction(d,v or 1)
        a4.append(p/CTX.sqrt(v*total) if v else CTX.mpf(0))
    assert S<=R<=total
    z=contrasts(a4)
    s=CTX.mpf(S.numerator)/(S.denominator*total)
    assert abs(sum(z)-s)<CTX.mpf('1e-50')
    u=CTX.mpf(total-R)/total
    e=CTX.mpf(R)/total-s
    masses=apportion([u,e]+(z+[0] if good else [0]*4+[s]))
    direct=even(P*P*U,(V or 1)*total)
    diag=even(D.numerator*U,D.denominator*total)
    z0,z1,z2,z3=masses[2:6]
    ss=z0+z1+z2+z3
    signals=[4*z0-ss,2*z1-z2-z3,ss-diag] if good else [0]*3
    return [int(good),sum(map(len,rows)),sum(r!=NA for r in grid)]+cols+masses+[direct,diag]+signals


def day(date,items):
    if date==BROKEN:
        return {key:[0]*43+[U*int(y>0)]+[0]*11 for key,(_,_,y) in items.items()}
    markets=[]
    for j in range(50):
        donors={key:grid[j] for key,(grid,_,_) in items.items() if grid[j]!=NA}
        markets.append((sum(donors.values()),set(donors)))
    return {key:measure(key,grid,total,markets) for key,(grid,total,_) in items.items()}


def records(panel,inputs):
    days=defaultdict(dict)
    for name,g in panel.groupby('ticker',sort=True):
        frame=inputs[name]
        ref=g.set_index('date')
        own=a.rebuild(frame)
        if not ref.index.equals(own.index) or q.different(own.rv,ref.rv).any():
            raise ValueError('RV')
        dates,z,daily=price_grid(frame)
        d=ref.index.to_numpy('datetime64[D]')
        ix=dates.searchsorted(d)
        assert np.array_equal(dates[ix],d)
        for t,k,y,loc in zip(d,ix,g.rv,g.index):
            if (daily[k]>0)!=(y>0):
                raise ValueError('zero')
            days[t][loc]=z[k].tolist(),daily[k],y
    matrix=np.zeros((len(panel),55),dtype='<i8')
    for t,data in days.items():
        for i,row in day(t,data).items():
            matrix[i]=row
    assert np.array_equal(matrix[:,43:50].sum(1),U*(panel.rv.to_numpy()>0))
    return matrix


def query(panel,rows,s):
    out=np.zeros((len(s),17,len(NAMES)),dtype='<i8')
    for j,(name,g) in enumerate(panel.groupby('ticker',sort=True)):
        d=g.date.to_numpy('datetime64[D]')
        idx=d.searchsorted(s)-1
        keep=idx>=0
        assert (d[idx[keep]]<s[keep]).all()
        out[keep,j]=rows[g.index[idx[keep]]]
    return out
