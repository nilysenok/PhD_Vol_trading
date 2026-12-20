"""Profile intercepts, with and without a geometric-mean constraint."""
from collections import defaultdict
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule, score
from . import issue,third,check_tenth
from .seventh import read


def fit(z,r,centered,fixed):
    n=22.+(r>0).sum(axis=0)
    a=1. if fixed else 0.
    lo,hi=0.,1.
    for _ in range(70):
        w=r*np.exp(-a*z)
        s=22.+w.sum(axis=0)
        if centered:
            left=max((s-n).min(),-n.min())
            right=(s-n).max()
            for _ in range(64):
                mid=.5*(left+right)
                if np.sum(np.log(s/(n+mid)))>0:
                    left=mid
                else:
                    right=mid
            full=n+mid
        else:
            full=n
        d=np.log(s/full)
        v=w*np.exp(-d)
        grad=a+np.sum(z*((r>0)-v))/17
        if fixed or abs(a-np.clip(a-grad,0.,1.))<1e-12:
            require(abs((n-22)-(v.sum(axis=0))+22*(1-np.exp(-d))+full-n).max()<1e-8,'KKT')
            require(not centered or abs(d.sum())<1e-10,'ZERO')
            return np.r_[a,d]
        x=(z*v).sum(axis=0)
        hess=np.sum(z*z*v)-np.sum(x*x/full)
        if centered:
            hess+=np.sum(x/full)**2/np.sum(1/full)
        if grad>0:
            hi=a
        else:
            lo=a
        trial=np.clip(a-grad/(1+hess/17),0.,1.)
        a=trial if lo<=trial<=hi else .5*(lo+hi)
    raise ArithmeticError('KKT_A')


def combine(K,V,hist):
    c=np.zeros((50,18))
    c[[13,14,38,39],0]=1.
    if hist:
        base=np.concatenate([t[0] for t in hist])
        z=np.log(np.concatenate([t[1] for t in hist],axis=1)/base)
        y=np.concatenate([t[2] for t in hist])
        r=np.where(y>0,y/base,0.)
        c=np.stack([fit(z[j%25],r,j>=25,j%25 in (13,14)) for j in range(50)])
    Z=np.tile(np.log(V/K),(2,1,1))
    return K*np.exp(c[:,0,None,None]*Z+c[:,None,1:]),c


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
        z=np.log(V/K)
        require(list(score.CONTROLS)[13:15]==["K839","S839"],"ID")
        nc=np.asarray(nested[key]['coef'])[:25,0,None,None]
        base=K*np.exp(nc*z[:25])
        for j,arr in enumerate(base):
            require(io.values_hash(arr)==fixed[key]['forecasts'][str(1434+j)],'NESTED')
        a,c=combine(K,V,hist)
        b,k=check_tenth.combine(B,V,second)
        require(a.shape==(50,len(y),17) and c.shape==(50,18) and
                np.all((c[:,0]>=0)&(c[:,0]<=1)) and np.all(c[[13,14,38,39],0]==1.),'FORM')
        da,dr=compare(a,b,key)
        diff=issue.compare_all(c,k,1e-9)
        for func,inp,prior,out,coef in [(combine,K,hist,a,c),(check_tenth.combine,B,second,b,k)]:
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
                           shift=np.log(a/np.tile(base,(2,1,1))).mean((1,2)).tolist())
        locks[key]=dict(labels=io.values_hash(y),forecasts={str(1584+i):io.values_hash(t) for i,t in enumerate(a)},
                        history=len(hist),abs=da,rel=dr)
        if 'Q' in meta['block']:
            hist.append((K,V,y))
            second.append((B,V,y))
        print('CENTER',key,flush=True)
    return packets,locks,training,entries
