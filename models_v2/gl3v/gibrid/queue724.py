"""K727. Mature personal positions and bounded triple asymmetry."""
from itertools import combinations
from math import comb
import numpy as np

EPS=1.e-10
N=22
H=(1,5,22)
I,L,U=np.array(list(combinations(range(N),3))).T
INC=np.stack([np.flatnonzero((I==i)|(L==i)|(U==i)) for i in range(N)])
DELETE=np.stack([np.delete(np.arange(N),i) for i in range(N)])


def sign(x):
    return (x>EPS).astype(int)-(x< -EPS).astype(int)


def windows(panel,names,days,xp,asks):
    """Align the past target dates, preserving holes in each calendar."""
    if len(names)!=17 or len(set(names))!=17 or xp.shape!=(len(days),17,3):
        raise ValueError('shape')
    if not np.isfinite(xp).all() or (xp<=0).any() or (np.diff(days)<=np.timedelta64(0,'D')).any():
        raise ValueError('archive')
    dates=np.unique(panel.date.to_numpy('datetime64[D]'))
    r=np.full((len(dates),17,3),np.nan)
    u=np.full(r.shape,-1,int)
    idx=[]
    for i,name in enumerate(names):
        one=panel[panel.ticker==name]
        d=one.date.to_numpy('datetime64[D]')
        y=one.rv.to_numpy(float)
        stop=d.searchsorted(asks)
        if stop.min()<N or (d[1:]<=d[:-1]).any() or (y<0).any() or not np.isfinite(y).all():
            raise ValueError('history')
        idx.append(dates.searchsorted(d[stop[:,None]+np.arange(-N,0)]))
        for j,h in enumerate(H):
            start=days.searchsorted(d[:-h])
            use=start<len(days)
            use[use]=days[start[use]]==d[:-h][use]
            if name=='IRAO':
                use &= d[h:]!=np.datetime64('2015-01-20')
            v=dates.searchsorted(d[h:][use])
            origins=start[use]
            u[v,i,j]=origins
            r[v,i,j]=y[h:][use]/xp[origins,i,j]
    idx=np.stack(idx,1)
    if not np.all(dates[idx]<asks[:,None,None]):
        raise ValueError('future')
    median=np.full_like(r,np.nan)
    unequal=np.zeros(r.shape,bool)
    asynchronous=np.zeros(r.shape,bool)
    present=np.isfinite(r)
    roster=(present*np.left_shift(1,np.arange(17))[None,:,None]).sum(1)
    for i in range(17):
        cols=np.arange(17)!=i
        peer=np.sort(r[:,cols],axis=1)
        n=present[:,cols].sum(1)
        a,b=np.nonzero(n>=12)
        k=n[a,b]
        median[a,i,b]=(peer[a,(k-1)//2,b]+peer[a,k//2,b])/2
        hi=np.max(u[:,cols],axis=1)
        lo=np.min(np.where(present[:,cols],u[:,cols],len(days)),axis=1)
        unequal[:,i]=hi>lo
        asynchronous[:,i]=(present[:,i,None,:]&present[:,cols]&(u[:,cols]!=u[:,i,None,:])).any(1)
    def take(z):
        return z[idx,np.arange(17)[None,:,None]].transpose(0,1,3,2)
    rosters=roster[idx].transpose(0,1,3,2)&~(1<<np.arange(17))[None,:,None,None]
    return (take(r),take(median),take(asynchronous).any(-1),
            (rosters!=rosters[...,0,None]).any(-1),dates[idx],take(u),rosters,take(unequal).any(-1))


def ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a),where=b!=0)


def moments(x):
    # A gap after rank l contributes to triples with 1 or 2 points on its left.
    n=x.shape[-1]
    l=np.arange(1,n)
    r=n-l
    delta=np.diff(x,axis=-1)
    wt=delta*(l*r/2)/comb(n,3)
    return (wt*(l-r)).sum(-1),(wt*(n-2)).sum(-1)


def chunk(x):
    x=np.sort(x,axis=1)
    k,w=moments(x)
    kd,wd=moments(x[:,DELETE])
    left=x[:,L]-x[:,I]
    right=x[:,U]-x[:,L]
    widths=x[:,U]-x[:,I]
    j=ratio(right-left,widths)
    s=j.mean(1)
    t=ratio(k,w)
    sd=(j.sum(1)[:,None]-np.stack([j[:,a].sum(1) for a in INC],1))/comb(N-1,3)
    vd=ratio(kd,wd)-sd
    pair_gaps=np.diff(x,axis=1)*(np.arange(1,N)*np.arange(N-1,0,-1))
    np.testing.assert_allclose(w,1.5*pair_gaps.sum(1)/comb(N,2),rtol=1.e-11,atol=1.e-11)
    np.testing.assert_allclose(k,3*(x.mean(1)-x[:,L].mean(1)),rtol=1.e-10,atol=1.e-10)
    cov=((widths-w[:,None])*(j-s[:,None])).mean(1)
    np.testing.assert_allclose(t-s,ratio(cov,w),atol=1.e-10,rtol=0.)
    if np.max(abs(sd-s[:,None]))>6/N+EPS:
        raise ValueError('bounded deletion')
    return np.column_stack([w,s,t,sd.min(1),sd.max(1),vd.min(1),vd.max(1)])


def measure(x):
    a=x.reshape(-1,N)
    ok=np.isfinite(a).all(1)
    out=np.full((len(a),7),np.nan)
    indices=np.flatnonzero(ok)
    for start in range(0,len(indices),256):
        take=indices[start:start+256]
        out[take]=chunk(a[take])
    return np.moveaxis(out.reshape(*x.shape[:-1],7),-1,0)


def summaries(r,m):
    w,s,t,sl,sh,vl,vh=measure(r)
    wx,a,_,al,ah,_,_=measure(r-m)
    jm=measure(m)[1]
    info=np.stack([w,s,t,sl,sh,vl,vh,wx,a,al,ah,jm,r.mean(-1),
                   np.where(np.isfinite(s),(r>1).mean(-1),np.nan),
                   ratio(r.max(-1),r.sum(-1))],axis=-1)
    return info


def signals(info):
    w,s,t,sl,sh,vl,vh,wx,a,al,ah,_,mu,_,_=np.moveaxis(info,-1,0)
    for code,z,lo,hi,spread,other in [('S',s,sl,sh,w,mu-1),('V',t-s,vl,vh,w,t),('A',a,al,ah,wx,s)]:
        ready=np.isfinite(z)
        active=sign(z)!=0
        stable=active&(sign(z)==sign(lo))&(sign(z)==sign(hi))
        yield code,dict(ready=ready,active=active,positive=sign(z)>0,stable=stable,
                        opposite=(sign(s)*sign(other)<0 if code=='V' else sign(z)*sign(other)<0),
                        degenerate=spread==0,impact=np.maximum(abs(z-lo),abs(z-hi)),value=z,
                        distinct=ready&(abs(a-s)>EPS) if code=='A' else np.zeros_like(ready))
