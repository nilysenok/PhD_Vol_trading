"""К643. Assigning risk over names with zero total reciprocal change."""
import numpy as np
from . import queue639 as prior
from .queue639 import (panel_data,signals,admissible,PARENTS,CHANNELS,MODES,MODELS,
                       RULES,PAIRS,means,residual,solve)


def train(names,days,features,y,v,base):
    sample = prior.train(names,days,features,y,v,base)
    return sample,days,features


def members(a,count):
    return (a[:,:,2]>0)&(count>0)


def contrast(x,w):
    n = w.sum(axis=1,keepdims=True)
    m = np.where(w,x,0.).sum(axis=1,keepdims=True)/np.maximum(n,1)
    return np.where(w&(n>=2),x-m,0.),m


def assign(a,count,c,k,gamma):
    channel,mode = k
    i = 3*CHANNELS.index(channel)
    w = members(a,count)
    ready = w&(w.sum(axis=1,keepdims=True)>=2)
    x = a[:,:,5:]-c
    z = x[:,:,i]-gamma*x[:,:,i+2]
    if mode=='G':
        return np.where(ready,z,0.)
    if channel=='H':
        u = contrast(x[:,:,5],w)[0]
        if mode!='C':
            u = u*contrast(z,w)[1]
    else:
        u = contrast(x[:,:,i+2] if mode=='C' else z,w)[0]
    if mode=='L':
        # Move the next member's signal to this ticker, skipping unavailable names.
        rows = np.arange(len(a))
        nxt = w.argmax(axis=1)
        other = np.zeros_like(u)
        for j in range(16,-1,-1):
            other[:,j] = np.where(w[:,j],u[rows,nxt],0.)
            nxt = np.where(w[:,j],j,nxt)
        u = other
    return u


def fit(rows,ids,xx,w,r,count,c,projections,k):
    channel,mode = k
    i = 3*CHANNELS.index(channel)
    gamma = 0.
    if mode not in 'CE':
        if projections[channel] is None:
            return None
        gamma = projections[channel][1]
    old,data = rows
    u = assign(data,count,c,k,gamma)[old,ids]
    a = xx[:,(5 if channel=='H' else i+2) if mode=='C' else i]
    energy = np.sum(w*u*u)
    if energy<=1.e-20*np.sum(w*a*a) or np.ptp(u)==0.:
        return None
    rms = np.sqrt(energy/w.sum())
    scale = 1. if mode=='U' else rms
    if mode!='U' and abs(np.sum(w*(u/scale)**2)/w.sum()-1.)>1.e-10:
        raise ArithmeticError('scale')
    return gamma,rms,scale,*solve(u/scale,r,w)


def cap(b,shared):
    clipped = abs(b)>.5
    if shared:
        multiplier = .5/np.maximum(np.max(abs(b),axis=1,keepdims=True),.5)
        v = b*multiplier
        if max(abs(b.sum(axis=1)).max(initial=0.),abs(v.sum(axis=1)).max(initial=0.))>1.e-10:
            raise ArithmeticError('budget')
    else:
        v = np.clip(b,-.5,.5)
    return v,int(clipped.sum()),int(clipped.any(axis=1).sum())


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
        projections = {c0:residual(xx,ids,w,c,c0+'R') for c0 in CHANNELS}
    for k in MODELS:
        q = fit((old,past),ids,xx,w,r,count,c,projections,k) if n>=22 else None
        if q is None:
            gamma = rms = scale = theta = limit = kkt = 0.
        else:
            gamma,rms,scale,theta,limit,kkt = q
        def issue(a):
            b = (theta*(assign(a,count,c,k,gamma)/scale)
                 if q is not None else np.zeros(a.shape[:2]))
            v,clipped,reduced = cap(b,k[1]!='G')
            return base['XP'][:len(a)]/(1.+v),clipped,reduced,abs(v.sum(axis=1)).max()
        pred[k],clipped,reduced,imbalance = issue(x)
        for prefix in control or []:
            np.testing.assert_array_equal(pred[k][:len(prefix)],issue(prefix)[0])
        params.append(dict(rule=k,active_days=n,last=last,mass=w.sum(),gamma=gamma,
                           rms=rms,scale=scale,theta=theta,bound=limit,kkt=kkt,
                           clipped=clipped,identified=int(q is not None),
                           small=int((size<2).sum()),reduced=reduced,imbalance=imbalance))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,x,rows


def split(y,pred):
    ok = y>0.
    weights = ok/(17.*ok.sum(axis=0))
    mass = weights.sum(axis=1)
    def average(z):
        return np.sum(weights*z,axis=1)/np.where(mass>0.,mass,1.)
    r = np.where(ok,y/pred['XP'],0.)
    rt = average(r)
    rm = np.sum(weights*r)
    for row in prior.split(y,pred):
        b = pred['XP']/pred[row['signal']]-1.
        bt = average(b)
        bm = np.sum(weights*b)
        between = -np.sum(mass*(bt-bm)*(rt-rm))
        within = -np.sum(weights*(r-rt[:,None])*(b-bt[:,None]))
        if abs(row['sorting']-within-between)>1.e-11:
            raise ArithmeticError('date identity')
        yield dict(**row,mean_b=bm,within_date=within,between_date=between)
