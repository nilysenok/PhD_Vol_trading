"""K766. Controls for the local order of recorded close transitions."""
from hashlib import sha256
from fractions import Fraction as F
import numpy as np
from mpmath import mp
from . import queue762 as x
from .queue759 import UNIT,BROKEN,even,project

KEYS='x px v pv r pr'.split()
COLS='nd u direction j a b l mass r q ar xr vr px pv pr'.split()
INDEX=dict(x=12,v=13,r=29,px=34,pv=35,pr=36)
MAIN='1 n z n2 n3 n4 e2 e3 e4 ax av u direction j a b l t'.split()


def profile(d,grid,energy):
    days=[]
    out=[]
    for t,steps,y in zip(d,grid,energy):
        row=[None]*50
        if len(days)==22:
            for k,history in enumerate(zip(*days)):
                valid=[v for v in history if v is not None]
                if len(valid)>=11:
                    row[k]=even(sum(valid),len(valid))
            days.pop(0)
        out.append(row)
        days.append([even(v*v*UNIT,y) if y>0 and t!=BROKEN and v!=x.NA else None for v in steps])
    return out


def sign(name,t,k):
    key=f'K766|{name}|{t}|{k}'
    return 1-2*(sha256(key.encode()).digest()[0]%2)


def aligned(others,i,j):
    valid=[(r,f,h) for r,f,h in others if f>0 and x.NA not in r[i:j]]
    actual=x.donors([(r,f) for r,f,h in valid],i,j)
    if actual is None or not any(actual):
        return None
    profiles=[h[i:j] for _,_,h in valid]
    if any(None in a for a in profiles):
        return None
    n=len(valid)
    typical=[v[(n-1)//2]+v[n//2] for v in map(sorted,zip(*profiles))]
    return (actual,typical) if any(typical) else None


def measure(grid,total,others,name,t):
    if t==BROKEN or not total:
        return [0]*16
    data=[F(0)]*15
    nd=0
    data[3]=F(sum((2*k-51)*r*r for k,r in enumerate(grid,1) if r!=x.NA),50)
    data[4]=F(sum(r*abs(r) for r in grid if r!=x.NA))
    data[5]=F(sum(r*s for r,s in zip(grid,grid[1:]) if x.NA not in (r,s)))
    for i,j in x.runs(grid):
        returns=grid[i:j]
        e,X,V=x.local(returns)
        a=sum(max(0,v) for v in returns)
        b=sum(max(0,-v) for v in returns)
        limit=F(2*a*b,(a+b)**2)
        assert abs(V)<=limit
        eta=sign(name,t,i+1)
        data[0]+=e*F(i+j+1-51,50)
        data[1]+=e*F(a-b,a+b)
        data[2]+=e*limit
        data[12]+=eta*e*X
        data[13]+=eta*e*V
        if j-i<4:
            continue
        pair=aligned(others,i,j)
        if pair is None:
            continue
        nd+=1
        R,Q=[x.peer_time(returns,v) for v in pair]
        for k,value in zip([6,7,8,9,10,11,14],[1,R,Q,abs(R),X,V,eta*R]):
            data[k]+=value*e
    return [nd]+[round(y*UNIT/total) for y in data]


def records(panel,inputs):
    days={}
    positions=[]
    for name,g in panel.groupby('ticker',sort=True):
        dates,z,totals=x.price_grid(inputs[name])
        d=g.date.to_numpy('datetime64[D]')
        fv=x.prior(d,np.rint(g.rv.to_numpy()*1.e12).astype('i8').tolist(),name)
        ix=dates.searchsorted(d)
        assert np.array_equal(dates[ix],d)
        grids=z[ix].tolist()
        ys=[totals[k] for k in ix]
        hist=profile(d,grids,ys)
        for t,grid,f,h,y in zip(d,grids,fv,hist,ys):
            days.setdefault(t,{})[name]=(grid,f,h,y)
            positions.append((t,name))
    rows=[]
    for t,name in positions:
        grid,_,_,total=days[t][name]
        rows.append(measure(grid,total,[a[:3] for i,a in days[t].items() if i!=name],name,t))
    return np.array(rows,dtype='<i8')


def query(panel,rows,s):
    out=np.zeros((len(s),17,len(COLS)),dtype='<i8')
    for j,(name,g) in enumerate(panel.groupby('ticker',sort=True)):
        d=g.date.to_numpy('datetime64[D]')
        idx=d.searchsorted(s)-1
        keep=idx>=0
        assert (d[idx[keep]]<s[keep]).all()
        out[keep,j]=rows[g.index[idx[keep]]]
    return out


def geometry(rows,key,strong):
    signal=key[-1]
    use=rows[:,21]>0 if signal=='r' else rows[:,2:5].sum(1)>0
    n=int(use.sum())
    if not n:
        return dict(n=n,rank=0,without=0,raw=0.,rms=0.)
    names=MAIN+('nd mass ar xr vr q'.split() if signal=='r' else [])
    if not strong:
        remove=dict(x=['t'],v=['direction','j'],r=['q'])[signal]
        names=[a for a in names if a not in remove]
    col=dict(zip(x.NAMES+COLS,rows[use].T))
    col['1']=np.ones(n,dtype='i8')
    design=[(col[v]*(UNIT if v in ['1','n','z','n2','n3','n4','nd'] else 1)).tolist() for v in names+[key]]
    rank,without,ratio=exact(design)
    raw=float(mp.sqrt(mp.mpf(sum(t*t for t in design[-1]))/n)/UNIT)
    return dict(n=n,rank=rank,without=without,raw=raw,rms=ratio)


def exact(design):
    n=len(design)
    size=len(design[0])
    g=mp.matrix(n)
    for i,a in enumerate(design):
        for j,b in enumerate(design[:i+1]):
            g[i,j]=g[j,i]=sum(u*v for u,v in zip(a,b))
    # If ||I-GB||_inf < 1 then ||G^-1||_inf <= ||B||_inf/(1-||I-GB||_inf).
    try:
        inv=mp.inverse(g)
        error=mp.mnorm(mp.eye(n)-g*inv,mp.inf)
        if error<mp.mpf('1e-36') and mp.mnorm(inv,mp.inf)*mp.mnorm(g,mp.inf)<(1-error)*10**18:
            return n,n-1,float(1/(mp.sqrt(size*inv[n-1,n-1])*UNIT))
    except ZeroDivisionError:
        pass
    return next(project([[v*UNIT for v in column] for column in design],[n-1]))
