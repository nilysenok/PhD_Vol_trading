"""K728. Direct estimators using two mature legs of older forecasts."""
from itertools import combinations
import numpy as np
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES
from . import queue687 as prev

CHANNELS={k:k for k in 'SVA'}
MODELS='S V A SD VD AD N L F G H C PX Y'.split()
PAIRS=[(r,p) for r in CHANNELS for p in ('XP','N',r+'D')]
TRI=np.array(list(combinations(range(17),3)))


def controls(s):
    return [*PARENTS,s+'D','N','L','F','G','H','Y',*dict(S=[],V=['S','C'],A=['S','PX'])[s]]


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    for row in reciprocal(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in keys.items()})):
        row['signal']=keys[row['signal']]
        yield row


def window(panel,names,days,asks,xp=None):
    if (days[1:]<=days[:-1]).any() or len(names)!=17:
        raise ValueError('calendar')
    if xp is not None and (xp.shape!=(len(days),17,3) or not np.isfinite(xp).all() or (xp<=0).any()):
        raise ValueError('XP')
    cut=panel.date.max().to_datetime64().astype('datetime64[D]')+1
    v,y=prev.calendar(panel,names,days[days<cut],cut,xp is not None)
    if len(days)>len(v):
        raise ValueError('archive beyond prefix')
    valid=~np.isnat(v[:,:,:2]).any(2)
    donors=np.zeros_like(valid)
    median=np.full_like(valid,np.nan,dtype=float)
    if xp is not None:
        ratios=y/xp
        z=ratios[:,:,:2].mean(2)
    for i in range(17):
        pair=valid&valid[:,i,None]&(v[:,:,:2]==v[:,i,None,:2]).all(2)
        pair[:,i]=False
        n=pair.sum(1)
        ix=np.flatnonzero(n>=12)
        donors[ix,i]=True
        if xp is not None:
            cols=np.sort(np.where(pair[ix],z[ix],np.inf),axis=1)
            t=np.arange(len(ix))
            median[ix,i]=(cols[t,(n[ix]-1)//2]+cols[t,n[ix]//2])/2
    shape=(len(asks),17)
    ok=np.zeros(shape,bool)
    stamps=np.full((*shape,34+68+17),np.datetime64('NaT','D'))
    data=np.full((*shape,34,4),np.nan)
    if not len(days):
        return ok,stamps,data
    for i,name in enumerate(names):
        d=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        pos=d.searchsorted(asks)[:,None]+np.arange(-39,-5)
        if pos.min()<0:
            raise ValueError('history')
        origins=d[pos]
        valid_origin=(origins>=days[0]).all(1)
        idx=np.flatnonzero(valid_origin)
        u=days.searchsorted(origins[idx])
        if not np.array_equal(days[u],origins[idx]):
            raise ValueError('missing origin')
        good=donors[u,i].all(1)&~np.isnat(v[u[:,:17],i,2]).any(1)
        idx,u=idx[good],u[good]
        ok[idx,i]=True
        pairs=v[u,i,:2]
        mature=v[u[:,:17],i,2]
        if (pairs>=asks[idx,None,None]).any() or (mature>=asks[idx,None]).any():
            raise ValueError('unmatured')
        stamps[idx,i]=np.column_stack([days[u],pairs.reshape(len(idx),68),mature])
        if xp is not None:
            data[idx,i,:,:2]=ratios[u,i,:2]
            data[idx,i,:,2]=median[u,i]
            data[idx,i,:17,3]=ratios[u[:,:17],i,2]
    return ok,stamps,data


def support(tag,block,names,days,ready,stamps):
    for i,name in enumerate(names):
        use=ready[:,i]
        a=stamps[use,i]
        origins=min((len(np.unique(z[:34])) for z in a),default=0)
        targets=min((len(np.unique(z[34:])) for z in a),default=0)
        yield dict(branch=tag,block=str(block),ticker=name,requests=len(days),ready=use.sum(),
                   first=str(days[use][0]) if use.any() else '',last=str(days[use][-1]) if use.any() else '',
                   origins=origins,targets=targets)


def skew(x):
    z=x[:,TRI]
    a,b,c=np.moveaxis(np.sort(z,axis=2),2,0)
    w=c-a
    k=(c-b)-(b-a)
    j=np.divide(k,w,out=np.zeros_like(k),where=w>0)
    d=(w-w.mean(1,keepdims=True))*(j-j.mean(1,keepdims=True))/3.
    np.testing.assert_allclose(d.mean(1),(k.mean(1)-w.mean(1)*j.mean(1))/3,atol=1.e-11)
    np.testing.assert_allclose(x.mean(1)-k.mean(1)/3,b.mean(1),atol=1.e-11)
    return d,k.mean(1)


def center(pair):
    first,fifth,market=np.moveaxis(pair[:,:,:3],2,0)
    if not np.isfinite(pair[:,:,:3]).all() or (pair[:,:,:3]<0).any():
        raise ValueError('observations')
    z=(first+fifth)/2
    m=z.mean(1)
    d,k=skew(z)
    dx=skew(z-market)[0].mean(1)
    dm=skew(market)[0].mean(1)
    def high(x):
        y=x[:,TRI]
        return y==y.max(2,keepdims=True)
    b,c=high(first),high(fifth)
    joint=(b&c).any(2)&(b.sum(2)==1)&(c.sum(2)==1)
    freq=joint.mean(1)
    dz=d.mean(1)
    s=m-dz
    rates=dict(S=s,V=s+(joint*d).mean(1),A=m-dx,N=m,L=first.mean(1),F=fifth.mean(1),
               C=s+freq*dz,PX=m-dm,Y=m-k/3)
    return rates,dict(m=m,dz=dz,dx=dx,dm=dm,freq=freq)


def price(ready,data):
    if ready.shape!=data.shape[:2]:
        raise ValueError('shape')
    values={k:np.ones_like(ready,dtype=float) for k in MODELS}
    stats={k:np.full(ready.shape,np.nan) for k in ('m','dz','dx','dm','freq')}
    index=np.flatnonzero(ready)
    for start in range(0,len(index),128):
        take=index[start:start+128]
        a=data.reshape(-1,34,4)[take]
        now,raw=center(a[:,17:])
        old,_=center(a[:,:17])
        now.update({k+'D':old[k] for k in CHANNELS})
        now.update(G=old['N'],H=a[:,:17,3].mean(1))
        for k in values:
            if not np.isfinite(now[k]).all():
                raise ValueError('finite center')
            values[k].flat[take]=now[k]
        for k in stats:
            stats[k].flat[take]=raw[k]
    return {k:1+17/39*(np.clip(x,0.,2.)-1) for k,x in values.items()},stats,values
