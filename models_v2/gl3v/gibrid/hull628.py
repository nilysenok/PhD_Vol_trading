"""К631. A protected market response with horizon-dependent deviations."""
import numpy as np
from .hull627 import (Q,states,PARENTS,admissible,signals,exact,combine,dot,verify,CHANNELS)

H = (1,5,22)
MODES = 'RCGMS'
MODELS = tuple(a+k for a in CHANNELS for k in MODES)
RULES = PARENTS+MODELS
BASE = dict.fromkeys(MODELS,'XP')
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'GMSC']]


def closest(points):
    values = []
    for i,j in [(0,1),(1,2),(2,0)]:
        p = points[i]
        diff = tuple(v-u for u,v in zip(p,points[j]))
        sq = dot(diff,diff)
        t = min(Q(1),max(Q(0),-dot(diff,p)/sq)) if sq else Q(0)
        weights = [Q(0)]*3
        weights[i],weights[j] = 1-t,t
        values.append(tuple(weights))
    p = points[0]
    v,w = [tuple(b-a for a,b in zip(p,row)) for row in points[1:]]
    x,y,z = dot(v,v),dot(v,w),dot(w,w)
    det = x*z-y*y
    if det:
        r,s = -dot(p,v),-dot(p,w)
        a,b = (r*z-s*y)/det,(s*x-r*y)/det
        if min(a,b,1-a-b)>=0:
            values.append((1-a-b,a,b))
    def size(w):
        a = combine(points,w)
        return dot(a,a)
    w = min(values,key=size)
    a = combine(points,w)
    verify(points,w,a)
    return w,a


def train(names,days,features,observations):
    ok = features[:,:,0]>0
    for y,v,xp in observations:
        ok &= admissible(names,y,v)
    i,j = np.where(ok)
    n = ok.sum(axis=1)[i]
    r = np.column_stack([y[ok]/xp[ok] for y,v,xp in observations])
    dates = np.column_stack([v[ok] for y,v,xp in observations])
    if not np.isfinite(r).all() or (days[i,None]>=dates).any() or (dates[:,:-1]>=dates[:,1:]).any():
        raise ValueError('training')
    current = features[i,j,1:]
    false = features[i,(j+1)%17,1:]
    xs = np.stack((current,false),axis=1).reshape(len(i),2,3,2)
    if not np.array_equal(xs[:,0,:,0],xs[:,1,:,0]):
        raise ValueError('shift')
    grad = np.empty((2,3,3,2),dtype=object)
    for k,m,p,q in np.ndindex(grad.shape):
        grad[k,m,p,q] = exact(xs[:,k,m,q],r[:,p],n)
    return days[i],dates,1./n,r,xs,grad


def embed(points):
    return [(u,)+tuple(v if j==i else Q(0) for j in range(3)) for i,(u,v) in enumerate(points)]


def solve(mode,pts,n,x,r,w):
    points = pts if mode in 'GS' else embed(pts)
    cert = {}
    if mode=='S':
        rays = list(points)
    else:
        if mode=='M':
            a = combine(points,[Q(1,3)]*3)
        else:
            weights,a = closest(points)
            cert = {'g%d%d'%(i,j):str(value) for i,p in enumerate(points)
                    for j,value in enumerate(p)}
            cert.update({'w'+str(i):str(v) for i,v in enumerate(weights)})
            cert.update({'a'+str(i):str(v) for i,v in enumerate(a)})
            cert.update(squared=str(dot(a,a)))
        rays = [a]*3
    norms = np.array([np.hypot.reduce(np.array(a,dtype=float)) for a in rays])
    dirs = np.array([[a[0],a[1 if len(a)==2 else i+1]] for i,a in enumerate(rays)],dtype=float)
    if any(v==0 and any(a) for a,v in zip(rays,norms)):
        raise ArithmeticError('underflow')
    unit = np.divide(-dirs,norms[:,None],out=np.zeros_like(dirs),where=norms[:,None]>0.)
    z = np.einsum('ij,kj->ik',x,unit)
    energy = np.sum(w[:,None]*z**2,axis=0)
    if mode!='S':
        energy.fill(np.mean(energy) if mode=='M' else max(energy))
    if n<22:
        energy.fill(0.)
    steps = np.minimum(.5,norms/(22.+4.*energy)) if n>=22 else np.zeros(3)
    d = z*steps
    sums = np.sum(w[:,None]*(d*r-np.log1p(d)),axis=0)
    bound = -steps*norms+2.*energy*steps**2
    loss = np.mean(sums) if mode=='M' else sums
    if not np.isfinite(sums).all() or np.any(loss>bound+1.e-9):
        raise ArithmeticError('upper bound')
    return unit*steps[:,None],norms,energy,steps,sums,cert


def apply(archive,cut,x,bases):
    pred = [dict(b) for b in bases]
    params,certs = [[] for h in H],[[] for h in H]
    n,last = 0,''
    grad = np.full((2,3,3,2),Q(0),dtype=object)
    r,w,xx = np.empty((0,3)),np.empty(0),np.empty((0,2,3,2))
    if archive:
        s,v,w,r,xx = [np.concatenate(t) for t in zip(*(a[:-1] for a in archive))]
        if (v>=cut).any() or (s[:,None]>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
        for batch in archive:
            grad += batch[-1]
    for i,k in enumerate(CHANNELS):
        for suffix in MODES:
            mode = int(suffix=='C')
            coef,norm,energy,step,ds,cert = solve(suffix,grad[mode,i],n,xx[:,mode,i],r,w)
            z = x[:,:,1+2*i:3+2*i]
            if mode:
                z = np.roll(z,-1,axis=1)
            key = k+suffix
            for j,theta in enumerate(coef):
                if cert:
                    certs[j].append(dict(rule=key,**cert))
                params[j].append(dict(rule=key,active_days=n,last=last,norm=norm[j],
                    energy=energy[j],step=step[j],t0=theta[0],t1=theta[1],delta=ds[j]))
                den = 1.+np.einsum('tij,j->ti',z,theta)
                pred[j][key] = bases[j]['XP']/den
    for p in pred:
        if tuple(p)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in p.values()):
            raise ValueError('forecast')
    return list(zip(pred,params,certs))
