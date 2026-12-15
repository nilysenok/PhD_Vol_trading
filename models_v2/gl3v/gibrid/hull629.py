"""К632. Exact conflicts over past temporal scenarios."""
from itertools import combinations
import numpy as np
from .hull627 import (Q,states,PARENTS,admissible,signals,exact,combine,dot,verify,CHANNELS)
from .hull627 import closest as triangle

MODES = 'RCMQ'
MODELS = tuple(a+k for a in CHANNELS for k in MODES)
RULES = PARENTS+MODELS
BASE = dict.fromkeys(MODELS,'XP')
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'CMQ']]
PAIRS.extend((k+'Q','XP') for k in CHANNELS)


def closest(points):
    m = len(points)
    w = (Q(1),)+(Q(0),)*(m-1)
    a = tuple(points[0])
    for i,j in combinations(range(m),2):
        p = points[i]
        diff = tuple(v-u for u,v in zip(p,points[j]))
        sq = dot(diff,diff)
        t = min(Q(1),max(Q(0),-dot(diff,p)/sq)) if sq else Q(0)
        v = tuple(s+t*z for s,z in zip(p,diff))
        if dot(v,v)<dot(a,a):
            a = v
            w = tuple(1-t if k==i else t if k==j else Q(0) for k in range(m))
    if any(dot(b,a)<dot(a,a) for b in points):
        for triple in combinations(range(m),3):
            values,v = triangle([points[i] for i in triple])
            if not any(v):
                a = v
                weights = [Q(0)]*m
                for j,q in zip(triple,values):
                    weights[j] = q
                w = tuple(weights)
                break
    verify(points,w,a)
    return w,a


def train(names,days,features,y,v,base):
    ok = admissible(names,y,v)&(features[:,:,0]>0)
    i,j = np.where(ok)
    n = ok.sum(axis=1)[i]
    r = y[ok]/base['XP'][ok]
    if not np.isfinite(r).all() or (days[i]>=v[ok]).any():
        raise ValueError('training')
    return days[i],v[ok],n,r,features[i,j,1:].reshape(len(i),3,2)


def groups(s,mode):
    dates,idx = np.unique(s,return_inverse=True)
    idx = idx.ravel()
    if mode=='R':
        cls = idx>=len(dates)//2
    elif mode=='C':
        cls = idx%2==0
    elif mode=='Q':
        cls = s.astype('datetime64[M]').astype(int)//3
    elif mode=='M':
        cls = np.zeros(len(idx),int)
    else:
        raise ValueError('mode')
    return [np.flatnonzero(cls==k) for k in np.unique(cls)]


def solve(sets,s,n,x,r,total):
    counts = [len(np.unique(s[ix])) for ix in sets]
    assert sum(counts)==total and min(counts)>0
    pts = [tuple(exact(x[ix,j],r[ix],n[ix])*Q(total,c) for j in (0,1))
           for ix,c in zip(sets,counts)]
    weights,a = closest(pts)
    d = np.hypot(*map(float,a))
    if d==0. and any(a):
        raise ArithmeticError('underflow')
    u = -np.array(a,dtype=float)/d if d else np.zeros(2)
    z = np.einsum('ij,j->i',x,u)
    def means(values):
        return np.array([np.sum(values[ix]/n[ix])*total/c for ix,c in zip(sets,counts)])
    energy = max(means(z*z))
    step = min(.5,d/(22.+4.*energy))
    b = step*z
    delta = means(b*r-np.log1p(b))
    if not np.isfinite(delta).all() or max(delta)>-step*d+2.*energy*step**2+1.e-9:
        raise ArithmeticError('upper bound')
    rows = [dict(scenario=i,count=c,g0=str(p[0]),g1=str(p[1]),weight=str(q),
                 a0=str(a[0]),a1=str(a[1]),squared=str(dot(a,a)),delta=y)
            for i,(c,p,q,y) in enumerate(zip(counts,pts,weights,delta))]
    return step*u,d,energy,step,rows


def apply(archive,cut,x,base):
    pred = dict(base)
    params,certs = [],[]
    total,last = 0,''
    if archive:
        s,v,n,r,xx = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        total = len(np.unique(s))
        if total:
            last = str(v.max())
    for i,k in enumerate(CHANNELS):
        for mode in MODES:
            key = k+mode
            if total>=22:
                theta,d,a,t,rows = solve(groups(s,mode),s,n,xx[:,i],r,total)
            else:
                theta,d,a,t,rows = np.zeros(2),0.,0.,0.,[]
            certs.extend(dict(rule=key,**row) for row in rows)
            params.append(dict(rule=key,active_days=total,last=last,norm=d,
                               energy=a,step=t,t0=theta[0],t1=theta[1],scenarios=len(rows)))
            z = x[:,:,1+2*i:3+2*i]
            den = 1.+np.einsum('tij,j->ti',z,theta)
            pred[key] = base['XP']/den
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,certs
