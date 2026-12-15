"""К656. Breadth, exposure migration and historical curve correction."""
import numpy as np
from . import ratios653 as path
from .queue650 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,cosine,panel_data,pack19)


def extract(axis,raw,names,days,cut,h,anchors):
    pos=axis.searchsorted(days)
    if cut>days[0] or np.any(axis[pos]!=days) or (np.diff(pos)!=1).any():
        raise ValueError('dates')
    data,meta=path.assemble(days,raw[pos[:-1]],names,anchors,h)
    for n in (1,len(days)):
        truncated=raw[:pos[n-1]]
        prior={k:v[:n] for k,v in anchors.items()}
        check,other=path.assemble(days[:n],truncated[pos[:n-1]],names,prior,h)
        np.testing.assert_array_equal(data[:n],check)
        np.testing.assert_array_equal(meta[0][:n],other[0])
    return path.extend(data),meta


def contrast(data,j,mode):
    s,_,_,_,x=data
    use=ready(x,j)
    if not use.any():
        return np.empty(0)
    _,rows,count=np.unique(s[use],return_inverse=True,return_counts=True)
    z=x[use,26+12*j+MODES.index(mode)]
    return z-np.average(z,weights=1./count[rows])


def describe(key,names,days,out,meta):
    picks,v,m,a,k,ok,eta,q,b,f1,f22,cur,old=meta
    t=0
    for s,j in zip(days,picks):
        if key['h']==1:
            stamp=dict(branch=key['branch'],block=key['block'],s=str(s))
            if j<0:
                stamp.update(j='',latest='',M=0.,A0=0.,kappa=0.,degenerate=0,eta=0.)
            else:
                stamp.update(j=str(days[j]),latest=str(days[v[t].max()]),M=m[t,0],
                             A0=a[t,0],kappa=k[t,0],degenerate=int(not ok[t,0]),eta=eta[t,0])
            out['dates'].append(stamp)
        if j<0:
            continue
        for i,name in enumerate(names):
            out['graph'].append(dict(**key,s=str(s),ticker=name,v=str(days[v[t,i]]),
                q=q[t,i],b=b[t,i],F1=f1[t,i],F22=f22[t,i],current=cur[t,i],prior=old[t,i]))
        t+=1


def variation(data,j,all_modes=False):
    _,_,ids,_,past=data
    use=ready(past,j)
    cols=list(range(26+12*j,32+12*j))+[1+j,4+j]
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
            cols=path.cols(j,mode)
            b=np.zeros(active.shape)
            mu,scale,theta=np.zeros((17,4)),np.zeros(4),np.zeros(4)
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
                        [('center',mu[i]),('scale',scale),('theta',theta)] for k in range(4)}
                params.append(dict(rule=rule,index=i,n=int(n[i]),days=len(dates),
                    changed=int((pred[rule][:,i]!=base['XP'][:,i]).sum()),
                    capped=int((abs(b[:,i])>.5).sum()),kkt=kkt,
                    last=str(v[use].max()) if use.any() else '',**values))
    if tuple(pred)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in pred.values()):
        raise ArithmeticError('prediction')
    return pred,params
