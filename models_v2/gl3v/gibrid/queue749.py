"""K752: control the market and own effects without including them in the forecast."""
import numpy as np
from . import queue747 as c,queue748 as p


def features(x,z,wide):
    own=np.stack((x,x*x),axis=-1)
    own-=own.mean(1,keepdims=True)
    j=p.projected(z,wide)[0]
    q=np.broadcast_to(c.Q,j.shape)
    return np.concatenate([q,own,q*wide[:,None,None],j],axis=-1)


def orthogonal(a,w):
    gram=np.einsum('ij,ik->jk',a*w[:,None],a)
    val,b=c.span(gram[:34,:34])
    gamma=np.einsum('ij,kj,kl->il',b/val,b,gram[:34,34:],optimize=False)
    f=residual(a,gamma)
    sigma2=(w[:,None]*f*f).sum()/(16*w.sum()) if len(w) else 0.
    assert abs(np.einsum('ij,ik->jk',a[:,:34]*w[:,None],f)).max()<1.e-7
    return gamma,f,dict(rank34=len(val),rank50=len(c.span(gram)[0]),sigma2=sigma2)


def residual(a,gamma):
    return a[...,34:]-np.einsum('...i,ij->...j',a[...,:34],gamma)


def fit(f,w,y):
    gram=np.einsum('ij,ik->jk',f*w[:,None],f)
    g=np.einsum('ij,i->j',f,w*(1-y))
    return np.linalg.solve(gram+22*np.eye(16),g)


def balanced(F,theta,Q=c.Q):
    beta=np.einsum('ij,j->i',Q,theta)
    alt=np.einsum('ij,i->j',Q,np.roll(beta,1))
    v=np.einsum('tij,kj->kti',F,np.stack([theta,alt]))
    n=np.sqrt((v*v).sum(2))
    length=np.minimum(n.min(0),.5)
    length[length<=1.e-12]=0.
    b=v*np.divide(length,n,out=np.zeros_like(n),where=n>0)[:,:,None]
    assert np.abs(b).max()<=.5+1.e-14 and abs(b.sum(2)).max()<1.e-11
    np.testing.assert_allclose((b*b).sum(2),np.tile(length*length,(2,1)),atol=2.e-15,rtol=0.)
    return beta,dict(zero=(length==0.).sum(),cap=(length==.5).sum()),np.concatenate([b,-b])


def prepare(old,cut,j):
    if old:
        s,v,i=map(np.concatenate,list(zip(*old))[:3])
        if not ((s<v)&(v<cut)).all():
            raise ValueError('maturity')
        a=np.concatenate([q[3][j] for q in old])
        dates,indices,count=np.unique(s,return_inverse=True,return_counts=True)
        w=1/count[indices]
        info=dict(days=len(dates),n=len(s),names=len(np.unique(i)))
    else:
        a=np.zeros((0,50))
        w=np.empty(0)
        info=dict(days=0,n=0,names=0)
    gamma,f,meta=orthogonal(a,w)
    info.update(meta)
    live=info['days']>=22 and info['names']==17 and meta['rank34']==34 and meta['rank50']==50 and meta['sigma2']>1.e-16
    return info,live,gamma,f,w


def issue(a,old,ready,prepared):
    info,_,gamma,f,w=prepared
    if not ready:
        return balanced(a[...,34:],np.zeros(16))
    std=np.sqrt(info['sigma2'])
    theta=fit(f/std,w,np.concatenate([q[4] for q in old]))
    return balanced(residual(a,gamma)/std,theta)


def effects(y,v,xp,adjust):
    ok=y>0
    w=1./(ok.shape[1]*ok.sum(0))[np.nonzero(ok)[1]]
    r=y[ok]/xp[ok]
    dates,index=np.unique(v[ok],return_inverse=True)
    for rule,u in adjust.items():
        b=u[ok]
        lin=w*b*(1-r)
        cost=w*(b-np.log1p(b))
        gain=lin-cost
        parts=np.bincount(index,weights=gain)
        delta=gain.sum()
        flips=int((np.sign(delta)*(delta-parts)<-1.e-12).sum()) if abs(delta)>1.e-12 else 0
        diff=price=0.
        if rule[-1]=='I':
            other=adjust[rule[0]+'S'][ok]
            diff=lin.sum()-np.sum(w*other*(1-r))
            price=cost.sum()-np.sum(w*(other-np.log1p(other)))
            np.testing.assert_allclose(diff-price,delta-np.sum(w*(np.log1p(other)-r*other)),atol=1.e-13,rtol=0.)
        yield dict(rule=rule,linear=lin.sum(),cost=cost.sum(),gain=delta,square=(u*u).mean(),
                   dates=len(dates),win=(parts>1.e-12).sum(),flips=flips,dlinear=diff,dcost=price)
