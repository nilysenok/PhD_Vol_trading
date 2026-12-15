"""K803. Terminal return kernels and a common shift in forecast precision."""
import numpy as np
from scipy.special import ndtr
from . import queue799 as track,queue746 as prev

RULES=('W','H','U','D','S','R')
ORDER=('W','U','S')
LABELS=tuple(k+'_'+m for k in RULES for m in 'BCX')


def features(x,h):
    assert x.shape[1]==44
    n=len(x)
    if n==0:
        return np.zeros((0,6)),[np.zeros((0,k)) for k in [11,17,40]]
    _,a,_,z,_,energy=track.geometry(x)
    w=track.weight(z,h)
    e=np.where(z>0,2*ndtr(-z/np.sqrt(h+1))/(h+1),0.)
    U,D=track.age(w,a)
    sums=np.cumsum(x[:,22:],axis=1)
    scale=np.sqrt(np.array(energy,float))
    p=sums/scale[:,None]
    last=p[:,-1]
    X=np.column_stack([np.ones(n),x[:,:22].sum(1)/1100,(x[:,:22]==50).mean(1),
        np.log(np.sqrt(np.array(energy,float)/22)*1.e-10),last,abs(last),p.mean(1),
        (p*((2*np.arange(1,23)-23)/21)).mean(1),last-p.min(1),p.max(1)-last,a.mean(1)])
    wide=np.column_stack([X,a.reshape(n,3,7).mean(2),w.reshape(n,3,7).mean(2)])
    side=np.sign(sums[:,-1:]-sums[:,:-1])
    groups=[]
    c=np.zeros((n,2))
    t=np.zeros((n,2))
    for k in range(3):
        part=slice(7*k,7*(k+1))
        for j,sign in enumerate([1,-1,0]):
            g=side[:,part]==sign
            count=g.sum(1)
            sw=(w[:,part]*g).sum(1)
            groups.extend([count/21,(a[:,part]*g).sum(1)/21,sw/21])
            if sign:
                center=(w[:,part]-sw[:,None]/np.maximum(count,1)[:,None])*g
                ids=np.arange(7)[None,:]
                indices=np.where(g,ids,-1)
                before=np.roll(np.maximum.accumulate(indices,axis=1),1,axis=1)
                ix=np.where(before<0,indices.max(1)[:,None],before)
                ar=np.take_along_axis(a[:,part],ix,axis=1)
                c[:,j]+=(a[:,part]*center).sum(1)/21
                t[:,j]+=(ar*center).sum(1)/21
    within=c.sum(1)
    split=np.column_stack([X,*groups,4*within,4*(U-within)])
    signals=np.column_stack([w.mean(1),e.mean(1),4*U,4*D,4*(c[:,0]-c[:,1]),4*(t[:,0]-t[:,1])])
    assert split.shape==(n,40) and np.isfinite(split).all() and (abs(signals)<=1+1.e-12).all()
    return signals,[X,wide,split]


def rank_mask(s):
    if s.size==0 or s[0]==0:
        return np.zeros(s.size,bool)
    rel=s/s[0]
    if ((abs(rel-1.e-10)<=1.e-12)&(rel>1.e-13)).any():
        raise ValueError('cutoff')
    return rel>1.e-10


def project(X,y):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    use=rank_mask(s)
    coeff=np.einsum('ip,ij->pj',v[use],np.einsum('ni,nj->ij',u[:,use],y)/s[use,None])
    delta=y-np.einsum('ni,ij->nj',X,coeff)
    sigma=np.sqrt((delta**2).mean(0)) if len(y) else np.zeros(2)
    if min(sigma)>1.e-7:
        x=delta/(4*sigma+abs(delta))
        cos=abs(x.prod(1).sum())/np.prod(np.linalg.norm(x,axis=0))
    else:
        cos=0.
        x=np.zeros_like(y)
    rank=int(use.sum())
    ok=len(y)>=22 and len(y)-rank>=5 and min(sigma)>1.e-7 and cos<1-1.e-6
    return rank,coeff,sigma,x,float(cos),bool(ok)


def prepare(old,cut,names,h):
    info=prev.support(old,cut)
    if info['n']:
        s,v,issuer,z,ratio=map(np.concatenate,zip(*old))
    else:
        issuer,z,ratio=np.zeros(0),np.zeros((0,44),int),np.empty(0)
    personal,details,states=[],[],{}
    for j,name in enumerate(names):
        rows=issuer==j
        y,controls=features(z[rows],h)
        coeffs=[]
        partial=[]
        cosines={}
        ok=True
        for k,X in enumerate(controls):
            rank,coef,sigma,x,cos,passed=project(X,y[:,2*k:2*k+2])
            for i,val in enumerate(sigma):
                details.append(dict(ticker=name,rule=RULES[2*k+i],rank=rank,sigma=val))
            cosines['c'+RULES[k*2]]=cos
            ok=ok and passed
            coeffs.append((coef,sigma))
            partial.append(x)
        personal.append(dict(ticker=name,n=len(y),ok=int(ok),**cosines))
        if ok:
            states[j]=(coeffs,np.column_stack(partial),ratio[rows])
    info.update(active_names=len(states))
    if info['days']<22 or info['names']<17 or len(states)<9:
        states={}
    return info,personal,details,states


def solve(x,rho):
    assert np.isfinite(rho).all() and (rho>0).all()
    def slope(t):
        return (x*(rho-1/(1+t*x))).sum()+22*t
    a,b=-.5,.5
    if slope(a)>=0:
        return a
    if slope(b)<=0:
        return b
    for _ in range(64):
        t=(a+b)*.5
        if slope(t)>0:
            b=t
        else:
            a=t
    return (a+b)*.5


def transport(B,XP,a):
    k=XP/B
    limit=.5/np.maximum(k,1)
    v=np.clip(a,-limit,limit)
    return B/(1+a),B/(1+v),XP/(1+k*v),v
