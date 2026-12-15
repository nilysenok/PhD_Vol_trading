"""K734. Calendar-preserving responses to two successive observations."""
import numpy as np
from . import queue728 as prior
from . import state592 as old
from .cache621 import PARENTS
from .open619 import admissible
from .queue722 import optimize

CHANNELS={k:k+'T' for k in 'SRO'}
FIELDS='S R O SF RF OF I B0 N'.split()
MODELS=[k+t for k in CHANNELS for t in 'TGPF']+['I','B0','N']
PAIRS=[(k+'T',b) for k in CHANNELS for b in ['XP',k+'G',k+'P',k+'F','I','B0','N']]


def controls(s):
    return [*PARENTS,s+'G',s+'P',s+'F','I','B0','N']


def split(y,pred):
    remap=dict(zip(prior.CHANNELS.values(),CHANNELS.values()))
    for row in prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in remap.items()})):
        row['signal']=remap[row['signal']]
        yield row


def replay(panel,names,cut,days,param):
    if days[0]<cut or (days[1:]<=days[:-1]).any() or list(param.ticker)!=names:
        raise ValueError('calendar')
    q=param.qP.to_numpy()
    v=param.vP.to_numpy()
    start=param.start.to_numpy()
    initial=np.ones(len(names))
    count=np.zeros((len(days),len(names)),int)
    values=[]
    for i,name in enumerate(names):
        rows=panel[panel.ticker==name]
        stamps=rows.date.to_numpy('datetime64[D]')
        if (stamps[1:]<=stamps[:-1]).any():
            raise ValueError('order')
        upto=stamps.searchsorted(days)
        y=rows.rv.to_numpy(float)[:upto[-1]].copy()
        if (y<0).any() or not np.isfinite(y).all():
            raise ValueError('value')
        if name=='IRAO':
            y[stamps[:len(y)]==old.BREAK]=np.nan
        first=np.flatnonzero(y[:stamps.searchsorted(cut)]>0)[:22]
        if start[i]!=(first[-1]+1 if len(first)==22 else 0):
            raise ValueError('initial position')
        if start[i]:
            initial[i]=y[first].mean()
            count[:,i]=upto-start[i]
        values.append((stamps[start[i]:len(y)],y[start[i]:]))
    if (count<0).any():
        raise ValueError('count')
    n=count.max()
    d=np.full((max(1,n),len(names)),np.datetime64('NaT','D'))
    obs=np.full(d.shape,np.nan)
    for i in np.flatnonzero(start):
        d[:count[-1,i],i],obs[:count[-1,i],i]=values[i]
    path=np.zeros((n+1,5,len(names),1))
    path[0,0,:,0]=np.log(initial)-1/44
    path[0,2]=1/22
    path[0,4,:,0]=v
    for j in range(n):
        live=count[-1]>j
        path[j+1][:,live]=old.update(path[j][:,live],q[live,None],v[live,None],obs[j,live])
    i=np.arange(len(names))
    before=np.maximum(count-2,0)
    latest=np.maximum(count-1,0)
    first,second=obs[before,i],obs[latest,i]
    ready=(count>=2)&np.isfinite(first)&np.isfinite(second)
    if (d[latest,i][ready]>=np.broadcast_to(days[:,None],ready.shape)[ready]).any():
        raise ValueError('calendar')
    prior_state=path[before,:,i,0].transpose(2,0,1)
    actual=path[count,:,i,0].transpose(2,0,1)
    return actual,v,start>0,ready,d[before,i],prior_state,first,second,q


def paired(raw):
    _,v,_,ready,_,state,first,second,q=raw
    a,b=first[ready],second[ready]
    missing=np.full_like(a,np.nan)
    f=np.stack([a,a,missing,missing,b,b,missing],1)
    s=np.stack([b,missing,b,missing,a,missing,a],1)
    ids=np.where(ready)[1]
    point=np.broadcast_to(state[:,ready,None],(5,*s.shape))
    def advance(st,obs):
        flat=st.reshape(5,-1,1)
        ix=np.repeat(ids,7)
        return old.update(flat,q[ix,None],v[ix,None],obs.ravel()).reshape(5,*s.shape)
    result=advance(advance(point,f),s)
    if (a==b).any():
        test=result[:,a==b,:]
        np.testing.assert_array_equal(test[:,:,:3],test[:,:,4:])
    return result


def signals(logs):
    both,earlier,last,empty,reverse,early2,last2=logs.T
    X=earlier-empty
    Y=last-empty
    J=both-earlier-last+empty
    J2=reverse-early2-last2+empty
    x,y=X+J/2,Y+J/2
    np.testing.assert_allclose(x+y,both-empty,atol=2.e-13,rtol=0.)
    def overlap(a,b):
        u=np.minimum(abs(a),abs(b))*np.sign(b)
        return np.where(a*b>0,u,0.),np.where(a*b<0,u,0.)
    z=np.stack([*overlap(x,y),.5*(J-J2),*overlap(X,Y),.5*(both-reverse),
                both-earlier,both-empty,.5*(J+J2)],axis=1)
    return np.tanh(.5*z)


def features(raw,h,base,prices):
    state,v,valid,ready=raw[:4]
    xp=old.forecast(state,v,h)
    xp[:,~valid]=base['B'][:,~valid]
    np.testing.assert_allclose(xp,base['XP'],rtol=1.e-9,atol=1.e-12)
    out=np.zeros((*ready.shape,len(FIELDS)))
    values=old.forecast(prices,v[np.where(ready)[1],None],h)
    np.testing.assert_allclose(values[:,0],xp[ready],rtol=1.e-12,atol=1.e-15)
    out[ready]=signals(np.log(values))
    return out


def design(hist,cut):
    if not hist:
        return np.empty(0,dtype='datetime64[D]'),np.empty((0,17),bool),np.empty((0,17,9)),np.empty((0,17))
    s,v,ok,x,r=[np.concatenate(t) for t in zip(*hist)]
    if (v[ok]>=cut).any() or np.isnat(v[ok]).any() or ((v<=s[:,None])&ok).any():
        raise ValueError('maturity')
    return s,ok,x,r


def support(key,names,cut,raw,x,y,mask,data,flags,out):
    s,ok,oldx,_=data
    ready,e=raw[3:5]
    trained=ok.any(0).sum()
    n=ok.any(1).sum()
    personal=(mask&(y>0)).sum(0).min()
    base=(trained==17 and n>=22)
    warm={a:base for a in ('I','B0','N')}
    for j,k in enumerate(CHANNELS):
        past=(abs(oldx[:,:,j])>1.e-10)&ok
        current=(abs(x[:,:,j])>1.e-10)&ready
        dates=past.any(1).sum()
        a=past.sum(0)
        b=current.sum(0)
        warm[k]=warm[k+'F']=base and dates>=22 and a.min()>=2
        if warm[k] and b.min()==0:
            out['failure'].append(dict(**key,signal=k))
        out['support'].append(dict(**key,signal=k,training_days=n,trained=trained,personal=personal,
            active=int(base and personal>0),available=flags.get('available'),eligible=flags.get('eligible'),
            dates=dates,train_min=a.min(),current_min=b.min(),warm=int(warm[k]),
            passed=int(warm[k] and personal>0 and b.min()>0)))
        for i,name in enumerate(names):
            val=x[ready[:,i],i,j]
            out['coverage'].append(dict(**key,signal=k,ticker=name,training=a[i],current=b[i],
                ready=len(val),before=(ready[:,i]&(e[:,i]<cut)).sum(),mean=val.mean() if len(val) else None,
                maximum=abs(val).max() if len(val) else None,rms=np.sqrt(np.mean(val**2)) if len(val) else None))
    return warm


def issue(names,x,xp,data,warm):
    _,ok,oldx,r=data
    rows=[]
    params={}
    for j,k in enumerate(FIELDS):
        if warm[k]:
            theta,_,info,w,est=optimize(oldx[:,:,j,None],r[:,:,None],ok)
        else:
            theta=np.zeros(18)
            info,w,est=np.zeros((3,17))
        for i,name in enumerate(names):
            rows.append(dict(rule=k,ticker=name,G=theta[0],P=theta[i+1],I=info[i],weight=w[i],theta=est[i]))
        if k in CHANNELS:
            params[k+'T']=j,est
            params[k+'G']=j,theta[0]
            params[k+'P']=j,theta[1:]
        else:
            params[k]=j,est
    result={}
    for rule in MODELS:
        j,t=params[rule]
        result[rule]=xp/(1+t*x[:,:,j])
        if not (np.isfinite(result[rule])&(result[rule]>0)).all():
            raise ArithmeticError('price')
    return result,rows
