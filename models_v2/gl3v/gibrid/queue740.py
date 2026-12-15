"""K743. Leader recurrence, background alignment and incoming risk."""
import numpy as np
from . import queue728 as prior
from .queue728 import replay,features,PARENTS,PHI
from .queue639 import solve
from .queue730 import train
from .open619 import admissible

CHANNELS={k:k+'R' for k in 'PGN'}
MODELS=['U']+[k+t for k in CHANNELS for t in 'RLC']
PAIRS=[(k+'R',b) for k in CHANNELS for b in ['XP','U',k+'L',k+'C']+list(CHANNELS.values())[:list(CHANNELS).index(k)]]


def controls(s):
    return [*PARENTS,'U',s+'L',s+'C']+list(CHANNELS.values())[:list(CHANNELS).index(s)]


def split(y,pred):
    remap=dict(zip(prior.CHANNELS.values(),CHANNELS.values()))
    for row in prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in remap.items()})):
        row['signal']=remap[row['signal']]
        yield row


def parts(a):
    tied=a==a.max()
    return tied*(a.max()/tied.sum()),np.where(tied,0.,np.sqrt(a))


def channels(a,f):
    x,v=parts(a)
    y,w=parts(f)
    overlap=(x*y).sum()
    shared=overlap-a.max()*f.max()/len(a)
    other=(v*w).mean()-v.mean()*w.mean()
    new=y*(a.max()-x)
    if abs(new.sum()-(a.max()*f.max()-overlap))>1.e-12:
        raise ArithmeticError('incoming')
    return shared,other,new-new.mean()


def layers(a,f):
    n=len(a)
    x,_=parts(a)
    y,_=parts(f)
    p,g,r=channels(a,f)
    placebo=channels(np.roll(a,1),f)
    ordered=np.concatenate([np.pad(np.sort(t),(17-n,0)) for t in (a,f)])
    controls=np.broadcast_to(ordered,(n,34))
    signals=np.stack(np.broadcast_arrays(p,placebo[0],g,placebo[1],r,placebo[2]),axis=1)
    return np.column_stack([a,f,x,y,np.full(n,n/17),np.full(n,a.max()*f.max()),controls,signals])


def positions(panel,names,days,raw,axis):
    d=raw[3]
    present=~np.isnat(d)&np.isfinite(raw[4])&(raw[4]>=0)
    grid=panel.pivot(index='date',columns='ticker',values='rv').loc[:,names]
    dates=grid.index.to_numpy('datetime64[D]')
    stop=dates.searchsorted(days[-1])
    matrix=grid.to_numpy(copy=True)[:stop]
    jumps=panel.pivot(index='date',columns='ticker',values='jump').loc[:,names].to_numpy()[:stop]
    dates=dates[:stop]
    slots=[np.flatnonzero(np.isfinite(v)) for v in matrix.T]
    if 'IRAO' in names:
        matrix[dates==np.datetime64('2015-01-20'),names.index('IRAO')]=np.nan
    ready=np.zeros_like(present)
    mask=np.zeros(len(days),dtype='<u4')
    values=np.zeros((*d.shape,46))
    for j,t in enumerate(dates.searchsorted(days)):
        if t<24:
            continue
        a,indices=[],[]
        for i in np.flatnonzero(present[j]):
            jump=jumps[t-2:t,i]
            if not np.isfinite(matrix[t-2:t,i]).all() or not np.isfinite(jump).all() or jump.min()<0:
                continue
            if dates[t-1]!=d[j,i] or dates[t-1]>=days[j]:
                raise ValueError('calendar')
            end=slots[i].searchsorted(t-2)
            if end<22:
                continue
            past=matrix[slots[i][end-22:end],i]
            if not np.isfinite(past).all() or past.min()<0 or past.mean()<=0:
                continue
            a.append(np.rint(1.e6*jump/(jump+past.mean()))/1.e6)
            indices.append(i)
        if len(indices)>=9:
            ready[j,indices]=True
            mask[j]=sum(1<<int(i) for i in indices)
            values[j,indices]=layers(*np.array(a).T)
    return ready,values,np.broadcast_to(ready.sum(1)[:,None],d.shape),mask


def signals(raw,inputs,xp,h):
    ready,measures,_,_=inputs
    _,v,_,_,y,x,w,A,C,D=raw
    p=PHI**(h+1)
    old=np.exp(x+p*w+.5*(A+2*p*C+p*p*(D-v)))
    u=(xp-old)/(xp+old)
    e=(y-xp)/(y+xp)
    values=np.concatenate((np.stack((u,e),axis=2),measures),axis=2)
    if not np.isfinite(values[ready]).all():
        raise ArithmeticError('coordinate')
    return np.where(ready[:,:,None],values,0.)


def project(w,i,x,now):
    mass=np.bincount(i,weights=w,minlength=17)
    mu=np.zeros((17,x.shape[1]))
    for j in np.flatnonzero(mass):
        who=(i==j)
        mu[j]=(x[who]*w[who,None]).sum(0)/mass[j]
    return x-mu[i],now-mu,mass


def direction(k,x,now,w):
    j=0 if k=='U' else (x.shape[1]-6+2*list(CHANNELS).index(k[0]))+int(k.endswith('L'))
    z,u=x[:,j],now[:,:,j]
    rank=0
    if k[-1] in 'RL':
        stop=x.shape[1]-6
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
