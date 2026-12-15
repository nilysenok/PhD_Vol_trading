"""К644. Trust in a name's relative inverse-variance allocation."""
import numpy as np
from .queue640 import (prior,train,members,assign,cap,split,fit,contrast,
                       panel_data,signals,admissible,PARENTS,CHANNELS,MODES,MODELS,
                       RULES,PAIRS,means,residual,solve)


def leverage(hist,query,weights,center):
    d = hist-center
    sd = np.sqrt(np.sum(weights[:,None]*d*d,axis=0))
    keep = (np.ptp(hist,axis=0)>0.)&(sd>0.)
    sd = np.where(keep,sd,1.)
    z = np.where(keep,d/sd,0.)
    rho = np.sum(weights*z[:,0]*z[:,1])
    x,y = np.where(keep,(query-center)/sd,0.).T
    dist = (2.*x*x-2.*rho*x*y+2.*y*y)/(4.-rho*rho)
    return 1./(1.+dist),1./(1.+.5*(x*x+y*y))


def overlap(hist,query,weights,previous,current):
    def share(z):
        return z[:,4]/(z[:,3]+z[:,4])
    a,b = share(query)[:,None],share(hist)[None,:]
    u,v = query[:,0,None],hist[None,:,0]
    bc = np.sqrt(a*b)+np.sqrt((1.-a)*(1.-b))
    length = np.minimum(u,v)/np.maximum(u,v)
    shared = current.astype(np.int32)@previous.astype(np.int32).T
    union = current.sum(axis=1)[:,None]+previous.sum(axis=1)[None,:]-shared
    return (bc*(shared/union)*length*weights).sum(axis=1),(bc*weights).sum(axis=1)


def strength(g):
    den = len(g)*np.sum(g*g)
    return max(g.sum(),0.)**2/den if den>0. else 0.


def confidence(k,old,past,x,count,c,w,ids,r,quarters,training):
    active = members(x,count)
    earlier = members(past,count)
    a,e = np.zeros_like(active,float),np.zeros_like(active,float)
    for i in np.flatnonzero(active.any(axis=0)):
        rows = ids==i
        dates = old[rows]
        hist = past[dates,i]
        at = active[:,i]
        now = x[at,i]
        weights = w[rows]/w[rows].sum()
        if k=='H':
            z,t = leverage(hist[:,[5,10]],now[:,[5,10]],weights,c[i,[0,5]])
        elif k=='A':
            z,t = overlap(hist,now,weights,earlier[dates],active[at])
        elif k=='D':
            g = w[rows]*(1.-r[rows])*training[dates,i]
            pos = np.unique(quarters[dates],return_inverse=True)[1]
            z,t = strength(np.bincount(pos,weights=g)),strength(g)
        else:
            raise ValueError(k)
        a[at,i],e[at,i] = z,t
    if not np.isfinite([a,e]).all():
        raise ArithmeticError('confidence')
    return np.clip(a,0.,1.),np.clip(e,0.,1.)


def weights(active,a,e):
    other = np.zeros_like(a)
    for row in range(len(a)):
        idx = np.flatnonzero(active[row])
        other[row,idx] = np.roll(a[row,idx],-1)
    return dict(R=a,L=other,E=e,G=active.astype(float),U=np.where(active,1.-a,0.),
                C=contrast(a,active)[1]*active)


def adapt(b,a):
    mass = a.sum(axis=1,keepdims=True)
    mid = (a*b).sum(axis=1,keepdims=True)/np.where(mass>0.,mass,1.)
    v = np.where((a>0.).sum(axis=1,keepdims=True)>1,a*(b-mid),0.)
    return cap(v,True)


def apply(archive,cut,x,base,control=None):
    pred = dict(base)
    params = []
    items = [t[0] for t in archive]
    n,last,w,ids,xx,r = prior.history(items,cut)
    count,mass,c = means(xx,ids,w)
    rows = [dict(ticker=i,count=count[i],weight=mass[i],
                 **{'x'+str(j):v for j,v in enumerate(c[i])}) for i in range(17)]
    size = members(x,count).sum(axis=1)
    if n>=22:
        days = np.concatenate([t[1] for t in archive])
        past = np.concatenate([t[2] for t in archive])
        s = np.concatenate([t[0] for t in items])
        old = days.searchsorted(s)
        if (days[1:]<=days[:-1]).any() or (days>=cut).any():
            raise ValueError('calendar')
        np.testing.assert_array_equal(days[old],s)
        np.testing.assert_array_equal(past[old,ids,5:],xx)
        quarters = days.astype('datetime64[M]').astype(int)//3
        projections = {c0:residual(xx,ids,w,c,c0+'R') for c0 in CHANNELS}
    for key in CHANNELS:
        model = key+'R'
        q = fit((old,past),ids,xx,w,r,count,c,projections,model) if n>=22 else None
        def parent(z):
            b = (theta*(assign(z,count,c,model,gamma)/scale)
                 if q is not None else np.zeros(z.shape[:2]))
            return cap(b,True)
        if q is None:
            gamma = rms = scale = theta = limit = kkt = 0.
        else:
            gamma,rms,scale,theta,limit,kkt = q
            train_b = parent(past)[0]
        def issue(z):
            b,clipped,reduced = parent(z)
            if q is not None:
                a,e = confidence(key,old,past,z,count,c,w,ids,r,quarters,train_b)
                trust = weights(members(z,count),a,e)
            else:
                trust = dict.fromkeys(MODES,np.zeros_like(b))
            for mode in MODES:
                u = trust[mode]
                v,cl,red = (b,clipped,reduced) if mode=='G' else adapt(b,u)
                yield key+mode,base['XP'][:len(z)]/(1.+v),dict(
                    clipped=cl,reduced=red,imbalance=abs(v.sum(axis=1)).max(),
                    trust=u.sum(),positive=int((u>0.).sum()),
                    parent_sq=np.sum(b*b),final_sq=np.sum(v*v))
        for k,value,stats in issue(x):
            pred[k] = value
            params.append(dict(rule=k,active_days=n,last=last,mass=w.sum(),gamma=gamma,
                               rms=rms,scale=scale,theta=theta,bound=limit,kkt=kkt,
                               identified=int(q is not None),small=int((size<2).sum()),**stats))
        for prefix in control or []:
            for k,value,_ in issue(prefix):
                np.testing.assert_array_equal(pred[k][:len(prefix)],value)
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,x,rows
