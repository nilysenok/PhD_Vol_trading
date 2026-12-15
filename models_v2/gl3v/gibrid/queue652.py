"""К655. Delayed response conditional on the more recent day."""
import numpy as np
from . import paths650,paths652 as path,tetrad648 as t
from .queue650 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,contrast,cosine,panel_data)


def pack19(x):
    return np.concatenate([x[:,:,26+12*j:32+12*j] for j in range(3)]+
                          [x[:,:,:6],x[:,:,32:33]],axis=2)


def signals(axis,rv,names,days,cut,h):
    if (axis[1:]<=axis[:-1]).any() or cut>days[0]:
        raise ValueError('calendar')
    before=max(0,axis.searchsorted(cut)-1)
    stop=axis.searchsorted(days[-1])
    z=t.histories(axis[:stop],rv[:stop],names)
    a,left,q,ix,valid=paths650.fit(z[:before])
    right=z[ix+1].mean(axis=0) if len(ix) else np.zeros_like(left)
    meta=(len(ix),str(axis[ix[-1]+1]) if len(ix) else '',q)
    stamp=axis.searchsorted(days)[:,None]-np.array([2,1])
    aligned=np.full(stamp.shape,np.datetime64('NaT','D'))
    aligned[stamp>=0]=axis[stamp[stamp>=0]]
    if np.any(aligned>=days[:,None]):
        raise ValueError('timestamp')
    out=np.zeros((len(days),17,62))
    use=(stamp[:,0]>=0)&valid
    use[use]=np.isfinite(z[stamp[use]]).all(axis=(1,2))
    old,now=stamp[use].T
    out[use]=path.build(a[0],z[old]-left,z[now]-right,(z[now]>0.).astype(float))
    net=np.stack((np.broadcast_to(left[:,None],a[0].shape),
                  np.broadcast_to(right[:,None],a[0].shape),a[0],a[1]),axis=-1)
    return out,aligned,net,meta
def extract(axis,raw,names,days,cut,h):
    features,aligned,net,meta = signals(axis,raw,names,days,cut,h)
    for n in (1,len(days)):
        stop = axis.searchsorted(days[n-1])
        first,prev,old,info = signals(axis[:stop],raw[:stop],names,days[:n],cut,h)
        np.testing.assert_array_equal(features[:n],first)
        np.testing.assert_array_equal(aligned[:n],prev)
        np.testing.assert_array_equal(net,old)
        assert info==meta
    return features,aligned,net,meta



def describe(key,names,net,meta):
    size,last,q=meta
    for i,left in enumerate(names):
        for j,right in enumerate(names):
            yield dict(**key,left=left,right=right,n=size,last=last,q=q,
                       **dict(zip(('centerX','centerY','A','J0'),net[i,j])))


def columns(j):
    return [0,1,2,3+j,28+12*j]


def variation(data,j,all_modes=False):
    _,_,ids,_,past=data
    use=ready(past,j)
    cols=columns(j)
    if all_modes:
        cols+=list(range(26+12*j,32+12*j))
    return all(len(rows)>1 and np.all(np.ptp(rows,axis=0)>1.e-12)
               for i in range(17) for rows in [past[use&(ids==i)][:,cols]])


def apply(archive,cut,x,base):
    data=merged(archive,cut)
    s,v,ids,r,past=data
    pred,params=dict(base),[]
    for j,key in enumerate(CHANNELS):
        use=ready(past,j)
        active=ready(x,j)
        dates,row,count=np.unique(s[use],return_inverse=True,return_counts=True)
        n=np.bincount(ids[use],minlength=17)
        valid=len(dates)>=22 and variation(data,j,True)
        for mi,mode in enumerate(MODES):
            rule=key+mode
            cols=columns(j)+([] if mode=='E' else [26+12*j+mi])
            b=np.zeros(active.shape)
            mu,scale,theta=np.zeros((17,6)),np.zeros(6),np.zeros(6)
            kkt=0.
            if valid:
                m=len(cols)
                mu[:,:m],scale[:m],theta[:m],kkt=path.fit(
                    past[use],ids[use],cols,r[use],1./count[row])
                z=(x[:,:,cols]-mu[:,:m])/scale[:m]
                b=np.where(active,np.einsum('tij,j->ti',z,theta[:m]),0.)
            if not np.isfinite(b).all():
                raise ArithmeticError('action')
            pred[rule]=base['XP']/(1.+np.clip(b,-.5,.5))
            for i in range(17):
                values={label+str(k):a[k] for label,a in
                        [('center',mu[i]),('scale',scale),('theta',theta)] for k in range(6)}
                params.append(dict(rule=rule,index=i,n=int(n[i]),days=len(dates),
                    changed=int((pred[rule][:,i]!=base['XP'][:,i]).sum()),
                    capped=int((abs(b[:,i])>.5).sum()),kkt=kkt,
                    last=str(v[use].max()) if use.any() else '',**values))
    if tuple(pred)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in pred.values()):
        raise ArithmeticError('prediction')
    return pred,params
