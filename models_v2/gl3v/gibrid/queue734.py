"""K737. Paired sessions with matching donor and endpoint sets."""
import numpy as np
from . import queue728 as prior, queue732 as bars
from .queue728 import replay,features,PARENTS,PHI
from . import queue733 as fit
from .queue733 import project
from .queue730 import train
from .open619 import admissible

CHANNELS={k:k+'R' for k in 'DPM'}
MODELS=['U']+[k+t for k in CHANNELS for t in 'RLC']
PAIRS=[(k+'R',b) for k in CHANNELS for b in ['XP','U',k+'L',k+'C']]


def controls(s):
    return [*PARENTS,'U',s+'L',s+'C']


def split(y,pred):
    remap=dict(zip(prior.CHANNELS.values(),CHANNELS.values()))
    for row in prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in remap.items()})):
        row['signal']=remap[row['signal']]
        yield row


def twins(prices):
    # batch, two personal dates, all instruments, price slots
    tw=bars.sliding_window_view(prices,12,axis=-1)
    present=np.isfinite(tw).all(-1).all(1)
    size=present.sum(axis=1,keepdims=True)-present.astype(int)
    ok=present&(size>=8)
    bits=1<<np.arange(17)[None,:,None]
    donors=np.where(ok,(bits*present).sum(1,keepdims=True)-bits,0).astype('<u4')
    steps=np.array([[1,2,4,5],[7,8,10,11]])
    active=present[:,None,:,:,None,None]
    r=np.log(np.where(active,tw[...,steps],1.)/np.where(active,tw[...,steps-1],1.))
    _,n,l,_=bars.pairing(r)
    sq=r*r
    S=np.zeros_like(r)
    Q=np.zeros_like(r)
    for i in range(17):
        S[:,:,i]=r[:,:,np.arange(17)!=i].sum(2)
        Q[:,:,i]=sq[:,:,np.arange(17)!=i].sum(2)
    t=bars.div((S*S-Q).sum(-1),Q.sum(-1)*(size[:,None,:,:,None]-1))
    w0,w1=np.moveaxis(n.mean(-1),1,0)
    def phases(value):
        return np.moveaxis(value[...,0]-value[...,1],1,0)
    x0,x1=phases(n)
    j0,j1=phases(t)
    p0,p1=phases(l)
    cols=np.stack([w1,w0,abs(x1),abs(x0),abs(j1),abs(j0),x1*x0/2,p1*p0/2,
        (x1-x0)*(j1-j0)/2,(x1+x0)*(j1+j0)/2],-1)
    m=ok.sum(-1)
    return donors,m,bars.div((cols*ok[...,None]).sum(-2),m[...,None])


def positions(panel,names,days,raw,axis,c):
    index=bars.calendar(panel,names,axis,days)
    d=raw[3]
    present=~np.isnat(d)
    if (index[present]<0).any() or (axis[index[present]]!=d[present]).any():
        raise ValueError('calendar')
    before=np.full_like(index,-1)
    for i,key in enumerate(names):
        clock=panel.loc[panel.ticker==key,'date'].to_numpy('datetime64[D]')
        pos=clock.searchsorted(days)-2
        ok=pos>=0
        before[ok,i]=axis.searchsorted(clock[pos[ok]])
        if np.any(before[ok,i]>=index[ok,i]):
            raise ValueError('order')
    pairs,rev=np.unique(np.stack([before,index],-1).reshape(-1,2),axis=0,return_inverse=True)
    data=c[np.maximum(pairs,0)].copy()
    data[pairs<0]=np.nan
    chunks=[twins(data[k:k+16]) for k in range(0,len(data),16)]
    donors,m,values=[np.concatenate(col)[rev.reshape(d.shape),np.arange(17)] for col in zip(*chunks)]
    ready=(m>0)&present&np.isfinite(raw[4])&(raw[4]>=0)
    return ready,values,m,donors


def signals(raw,inputs,xp,h):
    ready,measures,m,_=inputs
    _,v,_,_,y,x,w,A,C,D=raw
    p=PHI**(h+1)
    old=np.exp(x+p*w+.5*(A+2*p*C+p*p*(D-v)))
    u=(xp-old)/(xp+old)
    e=(y-xp)/(y+xp)
    w1,w0,x1,x0,j1,j0,a,b,d,f=np.moveaxis(measures,-1,0)
    values=np.stack([u,e,abs(e),u*abs(e),m/40,w1,w0,x1,x0,j1,j0,
                     u*(w1-w0),u*(w1+w0),a,b,d,f],axis=2)
    if not np.isfinite(values[ready]).all():
        raise ArithmeticError('coordinate')
    return np.where(ready[:,:,None],values,0.)


# Same layout, estimator and timing checks as K736.
BY_NAME=dict(zip(MODELS,fit.MODELS))


def direction(k,x,now,w):
    return fit.direction(BY_NAME[k],x,now,w)


def apply(hist,cut,x,ready,xp):
    prices,rows=fit.apply(hist,cut,x,ready,xp)
    assert [row['rule'] for row in rows]==list(BY_NAME.values())
    return ({k:prices[t] for k,t in BY_NAME.items()},
            [dict(row,rule=k) for k,row in zip(BY_NAME,rows)])
