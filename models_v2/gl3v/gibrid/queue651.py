"""K654. Per-date joint constraints, with delayed feedback."""
import numpy as np
from . import dual651 as d,queue650 as parent
from .queue650 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,contrast,cosine,describe,panel_data)


def pack19(x):
    return np.concatenate([x[:,:,26+12*j:32+12*j] for j in range(3)]+[x[:,:,0:1]],axis=2)


def coordinates(x,j):
    return tuple(x[:,:,1+7*j+i] if i in (0,1,4,5,6) else x[:,:1,1+7*j+i]
                 for i in range(7))


def build(raw,xp):
    data=np.zeros_like(raw)
    active=raw[:,:,32].all(axis=1)
    data[:,:,0]=active[:,None]
    for j in range(3):
        q=26+12*j
        coords=d.coordinates(xp,raw[:,:,q],active)
        for k,matrix in enumerate(coords):
            data[:,:,1+7*j+k]=matrix
        data[:,:,q:q+6]=d.steps(coords,(1.,1.,1.))[0]
        data[:,:,q+6:q+12]=(coords[3]>0.)[:,:,None]
        data[:,:,22+j]=coords[3]*coords[5]
    return data


def extract(axis,raw,names,days,cut,h,xp):
    prior,aligned,net,meta=parent.extract(axis,raw,names,days,cut,h)
    x=build(prior,xp)
    for n in (1,len(days)):
        stop=axis.searchsorted(days[n-1])
        old=parent.signals(axis[:stop],raw[:stop],names,days[:n],cut,h)[0]
        np.testing.assert_array_equal(x[:n],build(old,xp[:n]))
    return x,aligned,net,meta


def support_x(data,j):
    s,_,ids,_,past=data
    use=ready(past,j)
    cols=[26+12*j+2,22+j,26+12*j+5]
    ok=all(len(rows)>1 and np.all(np.ptp(rows,axis=0)>1.e-12)
           for i in range(17) for rows in [past[use&(ids==i)][:,cols]])
    dates,row,count=np.unique(s[use],return_inverse=True,return_counts=True)
    return cols,use,len(dates),1./count[row],ok


def apply(archive,cut,x,base):
    data=merged(archive,cut)
    s,v,ids,r,past=data
    pred,params,stats=dict(base),[],[]
    for j,key in enumerate(CHANNELS):
        coords=coordinates(x,j)
        cols,use,dates,weights,vary=support_x(data,j)
        n=np.bincount(ids[use],minlength=17)
        theta,kkt=np.zeros((2,3))
        if dates>=22 and vary:
            for k,ix in enumerate(cols):
                theta[k],kkt[k]=d.fit(past[use,ix],r[use],weights)
        actions,eta=d.steps(coords,theta)
        stats.append((coords[2][:,0],coords[3][:,0]>0.,eta,actions))
        for mode,k,idx in zip(MODES,range(6),(0,1,0,0,0,2)):
            rule=key+mode
            pred[rule]=base['XP']/(1.+actions[:,:,k])
            for i in range(17):
                params.append(dict(rule=rule,index=i,n=int(n[i]),days=dates,
                    varying=int(vary),theta=theta[idx],kkt=kkt[idx],
                    changed=int((pred[rule][:,i]!=base['XP'][:,i]).sum()),
                    last=str(v[use].max()) if use.any() else ''))
    if tuple(pred)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in pred.values()):
        raise ArithmeticError('prediction')
    return pred,params,stats


def details(key,days,stats,xp):
    for name,(v,use,eta,actions) in zip(CHANNELS,stats):
        mean=actions.mean(axis=1)
        rms=np.sqrt((actions**2).mean(axis=1))
        err=(xp[:,:,None]/(1.+actions)).sum(axis=1)/xp.sum(axis=1)[:,None]-1.
        for i,s in enumerate(days):
            row=dict(**key,s=str(s),channel=name,v=v[i],ready=int(use[i]),eta=eta[i])
            for k,mode in enumerate(MODES):
                row.update({'mean'+mode:mean[i,k],'error'+mode:err[i,k],'rms'+mode:rms[i,k]})
            yield row
