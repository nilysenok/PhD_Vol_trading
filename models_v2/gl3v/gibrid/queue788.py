"""K791. Conditional shape response, subject to past-only scale and maturity."""
import numpy as np
from .queue746 import support
from .queue773 import effects

KEYS='FPS'
ORDER='ORDTAMH'
LABELS=('K',)+tuple(k+'_'+a for k in KEYS for a in ORDER+'G')
LIMIT=1.e-10
CAP=1/12


def feature(dates,z,rv,s,base):
    n=len(s)
    assert z.shape==(len(dates),17,27) and rv.shape==z.shape[:2]
    idx=dates.searchsorted(s)[:,None]-np.arange(1,4)
    if idx.min()<0:
        good=idx.min(axis=1)>=0
        out=np.zeros((n,17,68))
        if good.any():
            out[good]=feature(dates,z,rv,s[good],base[good])
        return out
    assert (dates[idx]<s[:,None]).all()
    x=z[idx]
    donors=(x[:,:,:,0]>0).all(axis=1)
    take=donors[:,None,:]&~np.eye(17,dtype=bool)[None,:,:]
    count=take.sum(axis=-1)
    live=x[:,0,:,0].astype(bool)
    mask=live&np.roll(live,1,axis=1)&(count>=9)
    w=take.astype(float)/np.maximum(1,count)[...,None]
    last=x[:,0].astype(float)
    y=rv[idx[:,0]]
    first=np.where(live,y/(y+base),0.)
    assert np.isfinite(first).all()
    unit=last/1.e9
    for j in [1,3,4,6,7,9,10,12,13]:
        unit[:,:,j]=last[:,:,j]/50
    selected=[1,2,*range(3,15),19,20,21,22,23,18]
    own=np.concatenate((first[:,:,None],unit[:,:,selected]),axis=2)
    peer=np.einsum('tij,tjk->tik',w,own)
    a=x[...,24:27]/1.e9
    ownz=a[:,0]
    means=np.einsum('tij,tkjl->tkil',w,a)
    size=np.einsum('tij,tkjl->tkil',w,abs(a))
    signals=np.stack([ownz,np.roll(ownz,1,axis=1),means[:,0]-means[:,1],
                      means[:,1]-means[:,2],size[:,0]-size[:,1],size[:,0],size[:,1]],axis=-1)
    out=np.concatenate((mask[...,None],own,peer,count[...,None]/16,
                        abs(ownz),signals.reshape(n,17,21)),axis=-1)
    assert out.shape==(n,17,68)
    return np.where(mask[...,None],out,0.)


def standardize(frame,held,w):
    def average(x):
        return np.einsum('i,ij->j',w,x)/w.sum()
    center=average(frame)
    y=frame-center
    held=held-center
    rms=np.sqrt(average(y[:,:46]**2))
    def controls(x):
        c=np.divide(x[:,:46],rms,out=np.zeros_like(x[:,:46]),where=rms>LIMIT)
        return np.column_stack((np.ones(len(x)),np.clip(c,-3,3)))
    C=controls(y)
    Q=controls(held)
    gram=np.einsum('ji,jk->ik',C*w[:,None],C)+22*np.eye(C.shape[1])
    rhs=np.einsum('ji,jk->ik',C*w[:,None],y[:,46:])
    coef=np.linalg.solve(gram,rhs)
    def residual(z,t):
        return z[:,46:]-np.einsum('ji,ik->jk',t,coef)
    u=residual(y,C)
    v=residual(held,Q)
    scales=np.sqrt(average(u*u))
    def shrink(m):
        return np.clip(np.divide(m,scales,out=np.zeros_like(m),where=scales>LIMIT),-3,3)
    return scales,C,Q,gram,shrink(u),shrink(v)


def solve(x,r,w,anchor):
    def derivative(t):
        return (w[:,None]*x*(r[:,None]-1/(1+x*t))).sum(axis=0)+22*(t-anchor)
    a=np.full_like(anchor,-CAP)
    b=-a
    left=derivative(a)>=0
    right=derivative(b)<=0
    for _ in range(64):
        mid=(a+b)*.5
        d=derivative(mid)
        a=np.where(d<=0,mid,a)
        b=np.where(d>=0,mid,b)
    return np.where(left,-CAP,np.where(right,CAP,(a+b)*.5))


def prepare(history,start,held):
    info=support(history,start)
    if info['days']<22 or info['names']<17:
        return info,None,0
    dates,v,i,raw,target=map(np.concatenate,zip(*history))
    _,inv,counts=np.unique(dates,return_inverse=True,return_counts=True)
    w=1./counts[inv]
    scales,C,Q,gram,x,u=standardize(raw,held.reshape(-1,68)[:,1:],w)
    return info,(scales,C,Q,gram,x,u,i,target,w),int((scales>LIMIT).sum())


def apply(state,held,xp,names):
    shape=xp.shape
    active=held[:,:,0]>0
    if state is None:
        a=np.zeros(shape)
        sigma=common=np.zeros(21)
        personal=np.zeros((17,21))
        u=np.zeros(shape+(21,))
    else:
        sigma,C,Q,gram,x,u,i,ratio,w=state
        rhs=np.einsum('ji,j->i',C,w*(1-ratio))
        g=np.linalg.solve(gram,rhs)
        def control(c):
            return np.clip(np.einsum('ji,i->j',c,g),-.25,.25)
        a=control(Q).reshape(shape)*active
        r=ratio*(1+control(C))
        common=solve(x,r,w,np.zeros(21))
        personal=np.stack([solve(x[i==j],r[i==j],np.ones((i==j).sum()),common)
                           for j in range(17)])
        u=u.reshape(shape+(21,))*active[...,None]
    stakes={'K':a}
    params=[]
    for j,k in enumerate(KEYS):
        for l,item in enumerate(ORDER):
            col=j*len(ORDER)+l
            key=k+'_'+item
            stakes[key]=u[...,col]*personal[None,:,col]
            params.append(dict(rule=key,sigma=sigma[col],theta=common[col],**dict(zip(names,personal[:,col]))))
        stakes[k+'_G']=u[...,j*len(ORDER)]*common[j*len(ORDER)]
    assert tuple(stakes)==LABELS
    prices={'K':xp/(1+a)}
    for key,b in stakes.items():
        assert abs(b).max()<=.25+1.e-12
        if key!='K':
            prices[key]=prices['K']/(1+b)
        np.testing.assert_array_equal(prices[key][~active],xp[~active])
    return prices,stakes,params
