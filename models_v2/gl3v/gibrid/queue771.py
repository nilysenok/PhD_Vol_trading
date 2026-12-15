"""K774. Two disjoint measurements, with exact empirical phase identities."""
from functools import lru_cache
import numpy as np
from mpmath import mp
from .queue759 import UNIT as U,BROKEN


@lru_cache(maxsize=24000)
def shift(e,d):
    with mp.workdps(65):
        return int(mp.nint(mp.log(mp.mpf(d)/mp.mpf(e))*U))


@lru_cache(maxsize=150000)
def polar(num,den):
    with mp.workdps(65):
        z=mp.mpf(num)/(den*U)
        return int(mp.nint(mp.cos(z)*U)),int(mp.nint(mp.sin(z)*U))


def groups(vals):
    a=sum(vals[:8])
    b=sum(vals[8:])
    p=sum(vals[::2])
    q=sum(vals[1::2])
    numbers=[a,b,p,q,a+b,a-b,p-q]
    return [1,*numbers,*[v for k,d in zip(numbers,(8,8,8,8,16,8,8)) for v in polar(k,d)]]


def query(frame,s,names):
    if len(set(names))!=17 or list(names)!=sorted(names):
        raise ValueError('tickers')
    source=frame[frame.date<np.datetime64(s[-1],'D')]
    grid=source.pivot(index='date',columns='ticker',values='rv').reindex(columns=names).sort_index()
    axis=grid.index.to_numpy('datetime64[D]')
    prices=grid.to_numpy(float)
    ready=np.isfinite(prices)&(prices>0)
    if 'IRAO' in names:
        ready[axis==BROKEN,names.index('IRAO')]=False
    out=np.zeros((len(s),17,25),dtype='<i8')
    for l,end in enumerate(axis.searchsorted(s)):
        if end<2:
            continue
        e,d=end-2,end-1
        assert axis[e]<axis[d]<s[l]
        valid=ready[e]&ready[d]
        moves=[shift(float(prices[e,j]),float(prices[d,j])) if good else None
               for j,good in enumerate(valid)]
        for j in range(17):
            other=moves[:j]+moves[j+1:]
            count=16-other.count(None)
            out[l,j,22:]=count,int(axis[e].astype('i8')),int(axis[d].astype('i8'))
            if count==16:
                out[l,j,:22]=groups(other)
    return out


def statistics(n,tot,ab):
    if not n:
        return {k+str(j):0 for j in range(2) for k in ('v','l','q','over','zr','zi','negative','complex')},(0.,0.,0.)
    scale=n*U
    fields={}
    cov=[]
    real=[]
    imag=[]
    power=[]
    for j in (0,1):
        a,b=tot[1+2*j:3+2*j]
        x,y,z,t=tot[8+4*j:12+4*j]
        d,e=tot[18+2*j:20+2*j]
        v=n*ab[j]-a*b
        l=(x*x+y*y)*(z*z+t*t)
        q=d*d+e*e
        re,im=x*z+y*t,y*z-x*t
        u,w=re*d+im*e,im*d-re*e
        cov.append(v)
        real.append(u)
        imag.append(w)
        power.append(q)
        f=dict(v=v/(64*scale**2),l=l/scale**4,q=q/scale**2,over=int(l>q*scale**2),
               zr=u/scale**3,zi=w/scale**3,negative=int(u<0),complex=int(w!=0))
        fields.update({k+str(j):value for k,value in f.items()})
    return fields,((cov[0]-cov[1])/(64*scale**2),
                   (real[0]*power[1]-real[1]*power[0])/scale**5,
                   (imag[0]*power[1]-imag[1]*power[0])/scale**5)


def moments(records):
    raw=records[records[:,0]==1].tolist()
    n=len(raw)
    scale=max(n,1)*U
    total=list(map(sum,zip(*raw))) if raw else [0]*25
    ab=[sum(row[k]*row[k+1] for row in raw) for k in (1,3)]
    p,q=total[16:18]
    x=n*sum(row[16]**2 for row in raw)-p*p
    y=n*sum(row[17]**2 for row in raw)-q*q
    z=n*sum(row[16]*row[17] for row in raw)-p*q
    det=x*y-z*z
    assert det>=0
    low=min(total[k]**2+total[k+1]**2 for k in range(8,22,2))
    fields,gaps=statistics(n,total,ab)
    dev=[0.]*3
    if n>=2:
        for row in raw:
            rem=[u-v for u,v in zip(total,row)]
            cross=[v-row[k]*row[k+1] for v,k in zip(ab,(1,3))]
            sub=statistics(n-1,rem,cross)[1]
            dev=[max(d,abs(a-b)) for d,a,b in zip(dev,gaps,sub)]
    parts={name+str(j):total[8+2*j+t]/scale for j in range(7) for t,name in enumerate('cs')}
    result=dict(total=len(records),n=n,fifteen=(records[:,22]==15).sum(),few=(records[:,22]<15).sum(),
                **parts,det=det/scale**4,rank=int(det>0),minimum=(low/scale**2)**.5,**fields,
                dv=gaps[0],dr=gaps[1],di=gaps[2],dropv=dev[0],dropr=dev[1],dropi=dev[2])
    return result,int(4*low>=scale**2)
