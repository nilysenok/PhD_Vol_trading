"""One fixed forecast and asymmetric disagreement outside that forecast."""
from collections import defaultdict
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule, score
from . import issue,third,check_eighth
from .seventh import read
from .next import minimize


def design(K,V):
    z=np.log(V/K)
    def others(x):
        return (x.sum(axis=0)-x)/24.
    upper=np.log(others(V/K))-others(z)
    lower=others(z)+np.log(others(K/V))
    u=np.concatenate([upper,lower])
    require(np.min(u)>-1e-10,'JENSEN')
    return np.concatenate([z,z]),np.maximum(u,0.)


def combine(K,V,hist):
    c=np.zeros((50,2))
    if hist:
        samples=[]
        for base,bank,y in hist:
            mask=y>0
            samples.append((*design(base[mask],bank[:,mask]),y[mask]/base[mask]))
        w,t,r=(np.concatenate(part,axis=-1) for part in zip(*samples))
        c=np.array([minimize(a,b,r) for a,b in zip(w,t)])
    z,u=design(K,V)
    return K*np.exp(c[:,0,None,None]*z+c[:,1,None,None]*u),c


def release():
    packets,old,details,entries=third.release()
    require(details==read(3,'TRAIN') and old==read(3,'LOCK'),'PARENT')
    nested=read(7,'TRAIN')
    fixed=read(7,'LOCK')
    history=defaultdict(list)
    backup=defaultdict(list)
    locks={}
    training={}
    for key,(x,y,v,prog,alt) in packets.items():
        meta=schedule()[key]
        axis=meta['tag'],meta['h']
        hist,second=history[axis],backup[axis]
        require(len(hist)==len(second)==old[key]['history'],'PRIOR')
        bank=dict(x)
        with np.load(issue.OLD/'native'/(key+'.npz'),allow_pickle=False) as data:
            bank.update(dict(zip(data['rules'],data['forecasts'])))
        V=np.stack([bank[name] for name in score.CONTROLS])
        require(len(V)==25 and nested[key]['controls']==list(score.CONTROLS),'CONTROLS')
        K,B=prog[47],alt[47]
        require(io.values_hash(K)==old[key]['forecasts']['1281'],'1281')
        z,u=design(K,V)
        nc=np.asarray(nested[key]['coef'])[:25,0,None,None]
        base=K*np.exp(nc*z[:25])
        for j,arr in enumerate(base):
            require(io.values_hash(arr)==fixed[key]['forecasts'][str(1434+j)],'NESTED')
        a,c=combine(K,V,hist)
        b,k=check_eighth.combine(B,V,second)
        require(a.shape==(50,len(y),17) and c.shape==(50,2) and
                np.all((c>=[0.,-1.])&(c<=1)),'FORM')
        da,dr=compare(a,b,key)
        diff=issue.compare_all(c,k,1e-9)
        for func,inp,prior,out,coef in [(combine,K,hist,a,c),(check_eighth.combine,B,second,b,k)]:
            m=len(y)//2
            partial,w=func(inp[:m],V[:,:m],prior)
            compare(partial,out[:,:m],'PREFIX')
            issue.compare_all(w,coef,1e-9)
            p=inp.copy()
            p[m:]*=2.1
            q=V.copy()
            q[:,m:]*=.41
            compare(func(p,q,prior)[0][:,:m],out[:,:m],'POISON')
        a.setflags(write=False)
        b.setflags(write=False)
        packets[key]=(x,y,v,a,b)
        lo=np.tile(np.minimum(K,V),(2,1,1))
        hi=np.tile(np.maximum(K,V),(2,1,1))
        training[key]=dict(parent=old[key]['forecasts']['1281'],controls=list(score.CONTROLS),
                           coef=c.tolist(),error=diff,issued=K.size,
                           above=(a>hi*(1+1e-12)).sum((1,2)).tolist(),
                           below=(a<lo*(1-1e-12)).sum((1,2)).tolist(),
                           u=u.mean((1,2)).tolist(),shift=np.log(a/np.tile(base,(2,1,1))).mean((1,2)).tolist())
        locks[key]=dict(labels=io.values_hash(y),forecasts={str(1484+i):io.values_hash(t) for i,t in enumerate(a)},
                        history=len(hist),abs=da,rel=dr)
        if 'Q' in meta['block']:
            hist.append((K,V,y))
            second.append((B,V,y))
        print('SPREAD',key,flush=True)
    return packets,locks,training,entries
