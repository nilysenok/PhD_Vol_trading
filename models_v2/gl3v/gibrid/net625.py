"""К628. Estimation sharing on directed graphs without live donor variables."""
import numpy as np
from .net624 import (PARENTS,CHANNELS,IDS,OTHER,train,scales,standard,admissible,solve,
                     states,signals,design,columns,graph)

MODELS = ('A','G')+tuple(a+k for a in CHANNELS for k in 'IORCMD')
RULES = PARENTS+MODELS
PAIRS = [(k+a,k+b if b!='XP' else b) for k in CHANNELS for a,b in [('R','I'),('R','M'),('I','XP')]]


def transfer(w,score,info):
    own = score/(22.+info)
    direct = np.einsum('ij,j->i',w,own)
    rotated = np.einsum('ij,ij->i',w[IDS[:,None],OTHER],np.roll(own[OTHER],-1,axis=1))
    mean = own[OTHER].mean(axis=1)
    reverse = w.T/w.sum(axis=0)[:,None]
    inverse = np.einsum('ij,j->i',reverse,own)
    common = np.full(17,score.sum()/(22.+info.sum()))
    fitted = dict(I=own,O=common)
    for k,target in zip('RCMD',(direct,rotated,mean,inverse)):
        fitted[k] = (score+22.*target)/(22.+info)
    return fitted


def apply(archive,cut,x,base,W,names):
    pred = dict(base)
    params,scale = [],[]
    n,last = 0,''
    if archive:
        s,v,j,raw,y,w = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
    for r in ('A','G'):
        cols = columns(r)
        if n>=22:
            a = raw[:,cols]
            mu,sd = scales(a,w)
            beta,grad = solve(standard(a,mu,sd),y,w)
        else:
            mu,sd = np.zeros((2,len(cols)))
            beta,grad = np.zeros(len(cols)+1),0.
        z = standard(x[:,:,cols],mu,sd)
        adj = np.einsum('tij,j->ti',z,beta)
        pred[r] = base['XP']*np.exp(np.where(x[:,:,0]>0,adj,0.))
        params.append(dict(rule=r,active_days=n,last=last,gradient=grad,
                           **{'b'+str(i):u for i,u in enumerate(np.pad(beta,(0,8-len(beta))))}))
        scale.extend(dict(rule=r,col=k+1,mu=m,sd=u) for k,(m,u) in enumerate(zip(mu,sd)))
    table = []
    for pos,(k,col) in enumerate(zip(CHANNELS,(2,3,1))):
        score,info = np.zeros((2,17))
        mu,sd = np.zeros((2,1))
        if n>=22:
            a = raw[:,[col]]
            mu,sd = scales(a,w)
            z = standard(a,mu,sd)[:,1]
            score = np.bincount(j,weights=(y-1.)*z,minlength=17)
            info = np.bincount(j,weights=y*z*z,minlength=17)
        znew = standard(x[:,:,[col]],mu,sd)[:,:,1]
        estimates = transfer(W[pos],score,info)
        for i,name in enumerate(names):
            table.append(dict(signal=k,ticker=name,score=score[i],info=info[i],mu=mu.item(),sd=sd.item(),
                              **{suffix:b[i] for suffix,b in estimates.items()}))
        for suffix,b in estimates.items():
            adj = np.where(x[:,:,0]>0,znew*b,0.)
            pred[k+suffix] = base['XP']*np.exp(adj)
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('prediction')
    return pred,params,scale,table
