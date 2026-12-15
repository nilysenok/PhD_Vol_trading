"""K749. Convex correction in precision units. Past forecasts only."""
import numpy as np


def trainmask(names,y,v):
    return (y>0)&~((np.array(names)[None,:]=='IRAO')&(v==np.datetime64('2015-01-20')))


def support(history,cut):
    if not history:
        return dict(days=0,n=0,names=0,last='')
    s,v,i=map(np.concatenate,list(zip(*history))[:3])
    if not np.all((s<v)&(v<cut)):
        raise ValueError('immature')
    return dict(days=len(np.unique(s)),n=len(s),names=len(np.unique(i)),last=str(v.max()) if len(s) else '')


def exposures(P):
    assert P.shape[-1]==4 and np.max(np.abs(P.sum(axis=-1)-1))<1.e-12
    a,b,c,d=np.moveaxis(P,-1,0)
    return np.stack(((b+c)*.5+d,(b-c)*.5),axis=-1)


def solve(u,a,w,k,r):
    def slope(t):
        return np.sum(w*u*(r-1/(1+a+t*u)))+22*(t-k)
    low,high=-.25,.25
    if slope(low)>=0:
        return low
    if slope(high)<=0:
        return high
    for _ in range(64):
        mid=(low+high)*.5
        v=slope(mid)
        if v==0:
            return mid
        if v>0:
            high=mid
        else:
            low=mid
    return (low+high)*.5


def fit(history,cut,j):
    stats=support(history,cut)
    if stats['days']<22 or stats['names']<17:
        return 0.,0.,np.zeros(17),np.zeros((17,2))
    s,v,i,r,old=map(np.concatenate,zip(*history))
    x=old[:,j,:]
    means=np.stack([x[i==n].mean(0) for n in range(17)])
    u,z=(x-means[i]).T
    _,indices,count=np.unique(s,return_inverse=True,return_counts=True)
    w=1/count[indices]
    alpha=solve(u,0.,w,0.,r)
    a=alpha*u
    beta=solve(z,a,w,0.,r)
    indiv=np.array([solve(z[i==n],a[i==n],1.,beta,r[i==n]) for n in range(17)])
    return alpha,beta,indiv,means


def actions(x,alpha,beta,indiv,means):
    u,z=np.moveaxis(x-means,-1,0)
    a=u*alpha
    direction=z*indiv
    ans=np.stack([a,a+z*beta,a+direction,a+np.roll(direction,1,axis=1)])
    assert np.abs(ans).max()<=.5+1.e-12 and np.isfinite(ans).all()
    return ans


def effects(y,v,xp,adjust):
    valid=y>0
    w=1./(valid.shape[1]*valid.sum(0))[np.nonzero(valid)[1]]
    r=y[valid]/xp[valid]
    dates,index=np.unique(v[valid],return_inverse=True)
    for rule,u in adjust.items():
        b=u[valid]
        linear=w*b*(1-r)
        cost=w*(b-np.log1p(b))
        gain=linear-cost
        parts=np.bincount(index,weights=gain)
        delta=gain.sum()
        flips=int((np.sign(delta)*(delta-parts)<-1.e-12).sum()) if abs(delta)>1.e-12 else 0
        route=logpart=0.
        if rule[-1]=='I':
            other=adjust[rule[0]+'S'][valid]
            route=np.sum(w*r*(other-b))
            logpart=np.sum(w*(np.log1p(b)-np.log1p(other)))
            np.testing.assert_allclose(route+logpart,delta-np.sum(w*(np.log1p(other)-r*other)),atol=1.e-13,rtol=0.)
        yield dict(rule=rule,linear=linear.sum(),cost=cost.sum(),gain=delta,dates=len(dates),
                   win=(parts>1.e-12).sum(),flips=flips,route=route,logpart=logpart)
