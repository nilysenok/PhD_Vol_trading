"""K812. Test directional variation conditional on energy, breadth and coverage."""
import numpy as np
from . import queue808 as grid
from .queue796 import PEN,eligible,solve,effects

O=list(range(15))
SETS={'O':O,'A':O+[15],'R':O+[15,16],'S':O+[15,17],
      'H':O+[18],'M':O+[15,19],'D':O+[15,20]}
ORDER=('A_J','R_J','S_J')
LABELS=tuple(k+'_'+t for k in SETS for t in PEN)


def neighbours(p,N,T,r,ok,t):
    shape=p.shape[:2]+(5,10)
    valid=ok.reshape(shape)
    e=np.zeros(shape,bool)
    e[...,1:-1]=valid[...,:-2]&valid[...,1:-1]&valid[...,2:]
    w=p*e.reshape(p.shape)
    Z=w.sum(-1)
    te=np.divide((w*T).sum(-1),Z,out=np.zeros_like(Z),where=Z>0)
    P=(r>0).astype(int)
    after,before=np.roll(P,-1,axis=-1),np.roll(P,1,axis=-1)
    F=(w*N*(after-before)).sum(-1)
    both=w*N*(after+before)/2
    Bc=both.sum(-1)
    M=(both*(T-te[...,None])).sum(-1)
    ind=np.where(valid,np.arange(10),-1)
    prev=np.roll(np.maximum.accumulate(ind,axis=-1),1,axis=-1)
    prev=np.where(prev<0,ind.max(-1,keepdims=True),prev)
    rotated=np.take_along_axis(N.reshape(shape),prev,axis=-1).reshape(N.shape)
    H=4*(p*rotated*(T-t[...,None])).sum(-1)
    return F,Bc,M,H


def breadth(p,N,ok,dates):
    same=(dates[:,:,None]==dates[:,None,:])&~np.eye(dates.shape[1],dtype=bool)
    total=np.zeros(dates.shape)
    for k in range(0,50,10):
        span=slice(k,k+10)
        keep=ok[...,span]
        peers=same&keep.all(-1)[:,None,:]
        n=peers.sum(-1)
        valid=(n>=9)&(keep.sum(-1)>=2)
        b=np.einsum('tij,tjk->tik',peers,N[...,span].astype(float))/np.maximum(n[...,None],1)
        total+=valid*(p[...,span]*b).sum(-1)
    return total


def transform(data,B):
    stats=grid.signals(data)
    valid=(data[:,:,1]==3)
    ok=valid&stats['common']&(stats['Z']>0)
    r=data[:,:,5:]
    keep=(r!=grid.NA)&valid[...,None]
    x=np.where(keep,r,0).astype(float)**2
    q=x.sum(-1)
    p=x/np.maximum(q[...,None],1.)
    T=np.zeros_like(keep)
    for i,j in zip(*np.where(valid)):
        T[i,j,keep[i,j]]=grid.keys(r[i,j])[:,0]>data[i,j,3]
    N=keep&(r<0)
    n,t=stats['n'],stats['t']
    F,Bc,M,H=neighbours(p,N,T,r,keep,t)
    W=breadth(p,N,keep,data[:,:,0])
    G=grid.phase(N.astype(float),p*N,p,keep,data[:,:,0])[1]
    Gt=grid.phase(N*(T-t[...,None]),p*N,p,keep,data[:,:,0])[1]
    count=np.maximum(1,keep.sum(-1))
    z=np.stack([count/50.,q/(q+1.e20*B),n,t,n*t,N.sum(-1)/count,T.sum(-1)/count,
                (p*p).sum(-1),stats['Z'],stats['YS'],F,Bc,G,Gt,W,
                4*stats['A'],stats['R'],stats['S'],H,M,stats['D']],-1)
    z[~ok]=0.
    assert z.shape==B.shape+(21,) and np.isfinite(z).all() and (abs(z)<=2+1.e-12).all()
    return z,ok


def apply(state,rows,z,ok,xp,names):
    pred,actions,params={},{},[]
    for k,cols in SETS.items():
        if state is not None:
            ids,mu,x,rho=state
            design=np.ascontiguousarray(x[:,:,cols])
            test=(z[:,ids]-mu)[:,:,cols]
        for mode in PEN:
            rule=k+'_'+mode
            b=np.zeros_like(xp)
            norm=np.zeros(17)
            grad=0.
            if state is not None:
                beta,grad=solve(design,rho,mode)
                norm[ids]=np.linalg.norm(beta,axis=1)
                b[:,ids]=np.einsum('tip,ip->ti',test,beta)
                b[~ok]=0.
            for j,name in enumerate(names):
                params.append(dict(rule=rule,ticker=name,rows=rows[j],norm=norm[j],grad=grad))
            pred[rule]=xp*np.exp(b)
            assert np.isfinite(pred[rule]).all() and (pred[rule]>0).all()
            actions[rule]=b
    return pred,actions,params
