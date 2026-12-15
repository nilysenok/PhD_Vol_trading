"""K733. Separate a single update from its amplitude and confirmation."""
import numpy as np
from . import queue728 as prior
from .queue728 import replay,features,PARENTS,PHI
from .queue639 import solve
from .open619 import admissible

CHANNELS=dict(A='AR',T='TR',M='MR')
MODELS='U AR AL AC TR TL TC MR ML MC'.split()
PAIRS=[(k+'R',b) for k in CHANNELS for b in ['XP','U',k+'L',k+'C']+(['AR'] if k!='A' else [])]


def controls(s):
    return [*PARENTS,'U',s+'L',s+'C']+(['AR'] if s!='A' else [])


def split(y,pred):
    remap=dict(zip(prior.CHANNELS.values(),MODELS))
    for row in prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in remap.items()})):
        row['signal']=remap[row['signal']]
        yield row


def positions(panel,names,days,raw):
    d=raw[3]
    b=np.zeros((*d.shape,3))
    level=np.ones_like(b[:,:,0])
    valid=np.zeros_like(d,dtype=bool)
    for i,name in enumerate(names):
        rows=panel[panel.ticker==name]
        clock=rows.date.to_numpy('datetime64[D]')
        stop=clock.searchsorted(days)
        y=rows.rv.to_numpy(float)[:stop[-1]].copy()
        if name=='IRAO':
            y[clock[:len(y)]==prior.old.BREAK]=np.nan
        ids=np.flatnonzero((stop>=24)&~np.isnat(d[:,i]))
        if len(ids)==0:
            continue
        table=y[stop[ids,None]-np.arange(24,0,-1)]
        ok=np.all(np.isfinite(table)&(table>=0),axis=1)&(table[:,:21]>0).all(axis=1)
        ix=ids[ok]
        v=table[ok,-3:]
        np.testing.assert_array_equal(v[:,-1],raw[4][ix,i])
        if len(ix):
            B=table[ok,:21].mean(axis=1)
            level[ix,i]=B
            b[ix,i]=(v-B[:,None])/(v+B[:,None])
            valid[ix,i]=True
    donors=(d[:,:,None]==d[:,None,:])&(~np.eye(len(names),dtype=bool))&valid[:,None,:]
    count=donors.sum(2)
    peer=np.sum(donors[:,:,:,None]*b[:,None,:,1:],axis=2)/np.maximum(count[:,:,None],1)
    return valid&(count>=8),level,b,peer,count


def signals(raw,inputs,xp,h):
    ready,B,q,peers,count=inputs
    _,v,_,_,_,x,w,a,c,d=raw
    p=PHI**(h+1)
    old=np.exp(x+p*w+.5*(a+2*p*c+p*p*(d-v)))
    u=(xp-old)/(xp+old)
    two,one,b=q.transpose(2,0,1)
    lag,m=peers.transpose(2,0,1)
    values=np.stack([u,b,abs(b),one,abs(one),two,abs(two),m,abs(m),(xp-B)/(xp+B),
                     u*abs(b),u*abs(one),u*b*one,u*b*two,u*b*m,u*b*lag],axis=2)
    if not np.isfinite(values).all() or abs(values).max()>1.:
        raise ArithmeticError('coordinate')
    return np.where(ready[:,:,None],values,0.)


def train(s,v,ok,x,y,xp):
    i,j=np.where(ok)
    return s[i],v[ok],1./ok.sum(1)[i],j,x[ok],y[ok]/xp[ok]


def project(w,i,x,now):
    mass=np.bincount(i,weights=w,minlength=17)
    mu=np.zeros((17,16))
    for j in np.flatnonzero(mass):
        who=(i==j)
        mu[j]=(x[who]*w[who,None]).sum(0)/mass[j]
    return x-mu[i],now-mu,mass


def direction(k,x,now,w):
    j=0 if k=='U' else dict(A=10,T=12,M=14)[k[0]]+int(k.endswith('L'))
    z,u=x[:,j],now[:,:,j]
    rank=0
    if k[-1] in 'RL':
        stop=10 if k.startswith('A') else 11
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
