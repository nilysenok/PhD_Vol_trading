"""K833: physical-prefix nuisance products on fixed morning cohorts."""
import numpy as np
import pandas as pd
from . import pair591 as p


def basis(frame,s,names):
    info=p.query(frame,s,names)
    own=np.stack((info['A'],2*info['C']-1,np.tanh(info['J'])),axis=-1)
    ok=info['t']>=0
    size=ok.sum(1)
    ready=size>=10
    mean=np.sum(np.where(ok[:,:,None],own,0.),axis=1)/np.maximum(1,size)[:,None]
    common=np.broadcast_to(mean[:,None,:],own.shape)
    product=(common[:,:,:,None]*own[:,:,None,:]).reshape(len(s),17,9)
    z=np.concatenate((np.ones((*ok.shape,1)),common,own,product),axis=-1)
    z=np.where((ok&ready[:,None])[:,:,None],z,0.)
    assert np.isfinite(z).all() and (abs(z)<=1+1e-12).all()
    return z,ok&ready[:,None],info['B']


def ridge(z,target,prior):
    if len(z)<22:return np.zeros(z.shape[1])
    # Explicit non-BLAS sums avoid the platform's previously observed matmul flags.
    gram=np.einsum('ni,nj->ij',z,z)+22*np.eye(z.shape[1])
    rhs=np.sum(z*(target-prior)[:,None],axis=0)
    return np.linalg.solve(gram,rhs)


def predict(z,b,prior):
    return prior+np.sum(z*b,axis=-1)


def records(frame,s,names):
    z,ok,b=basis(frame,s,names)
    answers=[p.labels(frame,s,names,h) for h in (1,5,22)]
    y=np.stack([a for a,_ in answers],axis=-1)
    v=np.stack([a for _,a in answers],axis=-1)
    broken=(np.asarray(names)[None,:,None]=='IRAO')&(v==np.datetime64('2015-01-20'))
    valid=(y>0)&np.isfinite(y)&~np.isnat(v)&~broken
    complete=(ok.sum(1)>=10)&np.all(valid|~ok[:,:,None],axis=(1,2))
    maturity=np.max(np.where(ok,v[:,:,2],np.datetime64('1678-01-01')),axis=1)
    maturity[~complete]=np.datetime64('NaT')
    rho=np.divide(y,b[:,:,None],out=np.zeros_like(y),where=valid)
    mass=np.sum(np.where(ok[:,:,None],rho,0.),axis=1)/np.maximum(1,ok.sum(1))[:,None]
    share=np.divide(rho,mass[:,None,:],out=np.zeros_like(rho),where=mass[:,None,:]>0)
    np.testing.assert_allclose((share*mass[:,None,:])[complete],rho[complete],atol=1e-11,rtol=1e-11)
    return dict(s=s,z=z,ok=ok,b=b,y=y,v=v,rho=rho,mass=mass,share=share,
                complete=complete,maturity=maturity)


def sequential(data,outer):
    s,z,ok=data['s'],data['z'],data['ok']
    quarters=pd.PeriodIndex(s,freq='Q')
    periods=np.array([str(outer) if d.year==outer else str(q) for d,q in zip(pd.DatetimeIndex(s),quarters)])
    n=len(s)
    mh=np.ones((n,3));uh=np.ones((n,17,3));ch=np.zeros_like(uh);dh=np.ones_like(uh)
    error=np.zeros_like(uh);support=[]
    for block in pd.unique(periods):
        cut=np.datetime64(pd.Period(block,freq='Y' if block==str(outer) else 'Q').start_time,'D')
        now=periods==block
        past=(s<cut)&data['complete']&(data['maturity']<cut)
        assert np.all(data['v'][past][data['ok'][past]]<cut)
        common=z[:,0,:4] # common coordinates are identical even for nonmember names
        # First known member supplies the group common basis when name0 is unavailable.
        first=ok.argmax(1);common=z[np.arange(n),first,:4]
        if past.sum()>=22:
            for h in range(3):
                bm=ridge(common[past],data['mass'][past,h],1.)
                mh[now,h]=predict(common[now],bm,1.)
        for j in range(17):
            at=past&ok[:,j]
            for h in range(3):
                bu=ridge(z[at,j],data['share'][at,j,h],1.)
                bc=ridge(z[at,j],error[at,j,h],0.)
                bd=ridge(z[at,j],data['rho'][at,j,h],1.)
                uh[now,j,h]=predict(z[now,j],bu,1.)
                ch[now,j,h]=predict(z[now,j],bc,0.)
                dh[now,j,h]=predict(z[now,j],bd,1.)
            support.append(dict(block=str(block),ticker=j,groups=int(past.sum()),rows=int(at.sum())))
        # These labels are retrospective storage only. Future iterations require maturity<cut.
        error[now]=(data['mass'][now,None,:]-mh[now,None,:])*(data['share'][now]-uh[now])
    return dict(mhat=mh,uhat=uh,chat=ch,dhat=dh,error=error),pd.DataFrame(support)

