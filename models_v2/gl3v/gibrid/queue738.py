"""K741. Common persistence, exposure and individual participation."""
import numpy as np
from . import queue728 as prior, queue735 as profile
from .queue728 import replay,features,PARENTS,PHI
from . import queue733 as fit
from .queue733 import project
from .queue730 import train
from .open619 import admissible

CHANNELS={k:k+'R' for k in 'CBI'}
MODELS=['U']+[k+t for k in CHANNELS for t in 'RLC']
PAIRS=[(k+'R',b) for k in CHANNELS for b in ['XP','U',k+'L',k+'C']+(['CR'] if k!='C' else [])]


def controls(s):
    return [*PARENTS,'U',s+'L',s+'C']+(['CR'] if s!='C' else [])


def split(y,pred):
    remap=dict(zip(prior.CHANNELS.values(),CHANNELS.values()))
    for row in prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in remap.items()})):
        row['signal']=remap[row['signal']]
        yield row


def layers(a,f,beta):
    first=(a>0).astype(float)
    last=(f>0).astype(float)
    k,m=first.mean(),last.mean()
    p=(first-k)*(last-m)
    perm=(first-k)*(np.roll(last,1)-m)
    common=p.mean()
    b=beta-beta.mean()
    x=np.broadcast_arrays(a,f,abs(a),abs(f),first,last,k,m,k*m,
                          common,perm.mean(),common*b,common*np.roll(b,1),
                          p-common,perm-perm.mean())
    result=np.stack(x,axis=1)
    if np.max(abs(result[:,[11,12,13,14]].sum(0)))>1.e-12:
        raise ArithmeticError('centering')
    return result


def positions(panel,names,days,raw,axis,beta):
    d=raw[3]
    present=~np.isnat(d)&np.isfinite(raw[4])&(raw[4]>=0)
    grid=panel.pivot(index='date',columns='ticker',values='rv').loc[:,names]
    dates=grid.index.to_numpy('datetime64[D]')
    stop=dates.searchsorted(days[-1])
    matrix=np.rint(grid.to_numpy()[:stop]*1.e12)
    dates=dates[:stop]
    slots=[np.flatnonzero(np.isfinite(v)) for v in matrix.T]
    if 'IRAO' in names:
        matrix[dates==np.datetime64('2015-01-20'),names.index('IRAO')]=np.nan
    ready=np.zeros_like(present)
    mask=np.zeros(len(days),dtype='<u4')
    values=np.zeros((*d.shape,15))
    for j,t in enumerate(dates.searchsorted(days)):
        if t<24:
            continue
        a,f,indices=[],[],[]
        for i in np.flatnonzero(present[j]):
            if not np.isfinite(matrix[t-2:t,i]).all():
                continue
            if dates[t-1]!=d[j,i] or dates[t-1]>=days[j]:
                raise ValueError('calendar')
            end=slots[i].searchsorted(t-2)
            if end<22:
                continue
            past=matrix[slots[i][end-22:end],i]
            if not np.isfinite(past).all() or not (c:=sum(map(int,past))):
                continue
            a.append(profile.value(int(matrix[t-2,i]),c))
            f.append(profile.value(int(matrix[t-1,i]),c))
            indices.append(i)
        if len(indices)>=9:
            ready[j,indices]=True
            mask[j]=sum(1<<int(i) for i in indices)
            values[j,indices]=layers(np.array(a)/1.e6,np.array(f)/1.e6,beta[indices])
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


# Same layout, estimator and timing checks as K736.
BY_NAME=dict(zip(MODELS,fit.MODELS))


def direction(k,x,now,w):
    return fit.direction(BY_NAME[k],x,now,w)


def apply(hist,cut,x,ready,xp):
    prices,rows=fit.apply(hist,cut,x,ready,xp)
    assert [row['rule'] for row in rows]==list(BY_NAME.values())
    return ({k:prices[t] for k,t in BY_NAME.items()},
            [dict(row,rule=k) for k,row in zip(BY_NAME,rows)])
