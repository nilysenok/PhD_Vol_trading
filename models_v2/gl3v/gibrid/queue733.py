"""K736. Conditional forecast errors given the placement of price reversals."""
import numpy as np
from . import queue728 as prior, queue732 as bars
from .queue728 import replay,features,PARENTS,PHI
from .queue639 import solve
from .queue730 import train
from .open619 import admissible

CHANNELS={k:k+'R' for k in 'DRZ'}
MODELS=['U']+[k+t for k in CHANNELS for t in 'RLC']
PAIRS=[(k+'R',b) for k in CHANNELS for b in ['XP','U',k+'L',k+'C']]


def controls(s):
    return [*PARENTS,'U',s+'L',s+'C']


def split(y,pred):
    remap=dict(zip(prior.CHANNELS.values(),CHANNELS.values()))
    for row in prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in remap.items()})):
        row['signal']=remap[row['signal']]
        yield row


def positions(panel,names,days,raw,axis,c):
    index=bars.calendar(panel,names,axis,days)
    stats,donors,all0,_=bars.snapshot(c,index)
    d=raw[3]
    present=~np.isnat(d)
    if (index[present]<0).any() or (axis[index[present]]!=d[present]).any():
        raise ValueError('calendar')
    m=stats[:,:,2]
    ready=(m>0)&present&np.isfinite(raw[4])&(raw[4]>=0)
    price=c[np.maximum(index,0),np.arange(17)]
    valid=np.isfinite(price[...,1:])&np.isfinite(price[...,:-1])
    r2=np.log(np.divide(price[...,1:],price[...,:-1],out=np.ones(valid.shape),where=valid))**2
    concentration=bars.div((r2*r2).sum(-1),r2.sum(-1)**2)
    return ready,all0,concentration,bars.div(stats[:,:,3].astype(float),2*m),m,donors


def signals(raw,inputs,xp,h):
    ready,measures,a,q,m,_=inputs
    _,v,_,_,y,x,w,A,C,D=raw
    p=PHI**(h+1)
    old=np.exp(x+p*w+.5*(A+2*p*C+p*p*(D-v)))
    u=(xp-old)/(xp+old)
    e=(y-xp)/(y+xp)
    _,n,l,R,_,bg,neg,soft,Z,cross,same=np.moveaxis(measures,-1,0)
    values=np.stack([u,e,abs(e),u*abs(e),a,m/40,q,n,l,bg,(cross+same)/2,
                     u*n,u*l,R,neg,Z,soft],axis=2)
    if not np.isfinite(values[ready]).all():
        raise ArithmeticError('coordinate')
    return np.where(ready[:,:,None],values,0.)


def project(w,i,x,now):
    mass=np.bincount(i,weights=w,minlength=17)
    mu=np.zeros((17,17))
    for j in np.flatnonzero(mass):
        who=(i==j)
        mu[j]=(x[who]*w[who,None]).sum(0)/mass[j]
    return x-mu[i],now-mu,mass


def direction(k,x,now,w):
    j=0 if k=='U' else dict(D=11,R=13,Z=15)[k[0]]+int(k.endswith('L'))
    z,u=x[:,j],now[:,:,j]
    rank=0
    if k[-1] in 'RL':
        stop=11
        root=np.sqrt(w)
        coef,_,rank,_=np.linalg.lstsq(x[:,:stop]*root[:,None],z*root,rcond=1.e-10)
        if not np.isfinite(coef).all():
            raise ArithmeticError('projection')
        z=z-np.einsum('ij,j->i',x[:,:stop],coef)
        u=u-np.einsum('ijk,k->ij',now[:,:,:stop],coef)
    return z,u,rank


def apply(hist,cut,x,ready,xp):
    n=0
    last=''
    count=0
    if hist:
        s,v,w,i,a,r=[np.concatenate(t) for t in zip(*hist)]
        if (s>=v).any() or (v>=cut).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n=len(np.unique(s))
        count=len(v)
        if count:
            last=str(v.max())
        if n>=22:
            old,new,mass=project(w,i,a,x)
    rows=[]
    prices={}
    for k in MODELS:
        theta=rms=bound=kkt=0.
        rank=clipped=0
        active=False
        value=xp.copy()
        if n>=22:
            z,u,rank=direction(k,old,new,w)
            rms=np.sqrt(np.dot(w,z*z)/w.sum())
            if rms>1.e-10:
                active=True
                theta,bound,kkt=solve(z/rms,r,w)
                b=np.where(ready&(mass>0),theta*u/rms,0.)
                clipped=(abs(b)>.5).sum()
                value=xp/(1+np.clip(b,-.5,.5))
        if not (np.isfinite(value)&(value>0.)).all():
            raise ArithmeticError('price')
        prices[k]=value
        rows.append(dict(rule=k,theta=theta,rank=rank,rms=rms,bound=bound,kkt=kkt,
                    clipped=clipped,training_days=n,last=last,n=count,identified=int(active)))
    return prices,rows
