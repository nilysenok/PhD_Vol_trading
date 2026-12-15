"""K801. Fixed clock, exact rational paths of within-day moves."""
from fractions import Fraction
import numpy as np
import pandas as pd

BAD=np.datetime64('2015-01-20')


def endpoints(bars,d):
    t=bars.timestamp
    if t.empty or t.hasnans or not t.is_monotonic_increasing or t.duplicated().any():
        raise ValueError('time')
    price=bars.close.to_numpy(float)
    if not (np.isfinite(price)&(price>0)).all():
        raise ValueError('price')
    key=t.to_numpy('datetime64[D]')
    minute=((t-t.dt.normalize())/pd.Timedelta(minutes=1)).to_numpy()
    inside=(minute>=600)&(minute<=1100)
    if (minute[inside]%10).any():
        raise ValueError('clock')
    a=np.full((len(d),2),np.nan)
    slots=minute[inside]
    days=key[inside]
    for j,k in enumerate([600,1100]):
        match=(slots==k)&np.isin(days,d)
        idx=d.searchsorted(days[match])
        a[idx,j]=price[inside][match]
    a[d==BAD]=np.nan
    return a


def records(values):
    lo=hi=values[-1]
    code=length=balance=0
    for v in reversed(values[:-1]):
        side=1 if v<lo else -1 if v>hi else 0
        lo=min(lo,v)
        hi=max(hi,v)
        code=3*code+side+1
        length+=abs(side)
        balance+=side
    return code,length,balance


def path(shares,logsteps):
    def exact(a):
        u=1
        values=[]
        for r in a:
            u*=r
            values.append(u)
        return records(values)
    return exact(shares)+exact(reversed(shares))+records(np.cumsum(logsteps).tolist())


def query(d,day,s):
    assert (d[1:]>d[:-1]).all() and len(day)==len(d)
    cut=d.searchsorted(s)
    f=np.zeros((len(s),13),dtype='<i8')
    last=np.full(len(s),np.datetime64('NaT','D'))
    live=np.isfinite(day)
    ok=live.all(1)
    exact={j:Fraction(day[j,1])/Fraction(day[j,0]) for j in np.flatnonzero(ok)}
    v=np.zeros(len(d),np.int64)
    v[ok]=np.rint(1.e10*np.log(day[ok,1]/day[ok,0])).astype(np.int64)
    assert np.max(abs(v),initial=0)<2**55
    cache={}
    for i,k in enumerate(cut):
        if k<22:
            continue
        assert d[k-1]<s[i]
        last[i]=d[k-1]
        f[i,:2]=live[k-22:k].all(0)
        if not f[i,:2].all():
            continue
        f[i,2]=1
        if not (day[k-22:k,1]!=day[k-22:k,0]).any():
            continue
        if k not in cache:
            cache[k]=path([exact[j] for j in range(k-22,k)],v[k-22:k])
        f[i,3]=1
        f[i,4:]=cache[k]
    return f,last


def foreign(f,d):
    ok=f[:,:,3]>0
    match=(d[:,:,None]==d[:,None,:])&ok[:,None,:]&~np.eye(d.shape[1],dtype=bool)
    pos=f[:,None,:,6]>0
    neg=f[:,None,:,6]<0
    return np.stack([match.sum(2),(match&pos).sum(2),(match&neg).sum(2)],axis=-1)


def total(f,d):
    m=foreign(f,d)
    m[f[:,:,3]==0]=0
    return np.concatenate([f,m],axis=-1).astype('<i8')


def describe(z):
    first,last,complete,live=z[:,:4].sum(0)
    x,L,B,xr,Lr,Br,xq,Lq,Bq,m,plus,minus=z[z[:,3]==1,4:].T
    return dict(days=len(z),first=first,last=last,complete=complete,live=live,
        interior=((L>0)&(L<21)).sum(),reverse=(x!=xr).sum(),length=(L!=Lr).sum(),
        rounded=(x!=xq).sum(),balance=(B!=Bq).sum(),flip=(B*Bq<0).sum(),donors=(m>=9).sum(),
        sides=((m>=9)&(B!=0)&(plus>0)&(minus>0)).sum(),positive=(B>0).sum(),negative=(B<0).sum())


def support(z):
    f=z['live']>=22
    a=f and min(z[k] for k in ('interior','reverse','length'))>0
    s=a and z['sides']>=22 and min(z['positive'],z['negative'])>0
    return np.array([f,a,s],int)
