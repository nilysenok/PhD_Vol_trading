"""K720. Joint Brier losses for terminal changes."""
from hashlib import sha256
import numpy as np
from . import queue687,queue711,queue716

FIELDS='qlo qhi plo phi glo ghi qp_lo qp_hi qg_lo qg_hi gp_lo gp_hi dir_lo dir_hi sym_lo sym_hi price'.split()


def forecast(ch,v,x,j,current):
    use=~np.isnat(v)&(x<2)&np.isin(j,[1,2,4,8])
    if ch=='A' and np.any(~np.isin(j[use],[1,8])):
        raise ValueError('inversion')
    events=[1,8] if ch=='A' else [2,4]
    ready=(use.any(1).sum()>=22 and len(np.unique(v[use]))>=22 and use.any(0).all()
           and all(len(np.unique(v[use&(x==i)]))>=2 and len(np.unique(v[use&(j==e)]))>=2
                   for i,e in enumerate(events)))
    if not ready:
        p=[.5,0.,0.,.5] if ch=='A' else [.25]*4
        return False,np.broadcast_to(p,(*current.shape,3,4)).copy()
    def totals(mask):
        return np.stack([(mask&(j==b)).sum(0) for b in (1,2,4,8)],axis=1)
    k=totals(use)
    q=k.sum(0)/k.sum()
    base=(k+22*q)/(k.sum(1,keepdims=True)+22)
    def rules(value):
        if value==2:
            return np.stack((base,base,np.broadcast_to(q,base.shape)),axis=1)
        group=totals(use&(x==value))
        n=group.sum(axis=1,keepdims=True)
        p=np.where(n>0,(group+22*base)/(n+22),base)
        market=(group.sum(0)+22*q)/(group.sum()+22) if group.sum() else q
        return np.stack((base,p,np.broadcast_to(market,base.shape)),axis=1)
    table=np.stack([rules(i) for i in range(3)])
    if not (np.isfinite(table)&(table>=0.)&(table<=1.)).all():
        raise ValueError('probability')
    np.testing.assert_allclose(table.sum(-1),1.,rtol=0.,atol=1.e-12)
    return True,table[current,np.arange(17)]


def bounds(f,j):
    if not np.all((j>0)&(j<=15)):
        raise ValueError('label')
    opts=(j[:,None]&np.array([1,2,4,8]))>0
    err=f[:,:,None,:]-np.eye(4)[None,None,:,:]
    flip=err[:,:,:,[0,2,1,3]]
    directional=(((err-flip)/2)**2).sum(-1)
    sym=(((err+flip)/2)**2).sum(-1)
    loss=(err**2).sum(-1)
    np.testing.assert_allclose(directional+sym,loss,atol=1.e-14,rtol=0.)
    np.testing.assert_allclose(directional,(err[:,:,:,2]-err[:,:,:,1])**2/2,atol=1.e-14,rtol=0.)
    delta=f[:,1]-f[:,0]
    cost=(delta**2).sum(-1)
    np.testing.assert_allclose(loss[:,0]-loss[:,1],
                               -2*(delta[:,None]*err[:,0]).sum(-1)-cost[:,None],atol=1.e-14,rtol=0.)
    values=[]
    def pair(data):
        values.extend((np.where(opts,data,np.inf).min(1),np.where(opts,data,-np.inf).max(1)))
    for i in range(3):
        pair(loss[:,i])
    for a,b in [(0,1),(0,2),(2,1)]:
        pair(loss[:,a]-loss[:,b])
    pair(directional[:,0]-directional[:,1])
    pair(sym[:,0]-sym[:,1])
    return np.column_stack(values+[cost])


def prefix(panel,names,s,cut):
    early=panel[panel.date.to_numpy('datetime64[D]')<cut]
    axis=np.unique(early.date.to_numpy('datetime64[D]'))
    raw=queue711.quantized(early,axis,names)
    _,x=queue711.before(raw,axis.searchsorted(s))
    v,_=queue687.calendar(early[['date','ticker']],names,s,cut,False)
    j=[]
    for i,h in enumerate(queue687.H):
        masks,_=queue716.panel_masks(names,raw,axis,s,v[:,:,i],h)
        j.append(queue716.project(masks) if len(s) else np.empty((0,17,3),int))
    return v,x,j


def issue(train,states):
    v,x,j=train
    return {(r,k):forecast(ch,v[:,:,r],x[:,:,k+1],j[r][:,:,k],states[:,:,k+1])
            for r in range(3) for k,ch in enumerate(queue716.CHANNELS)}


def stripped(panel,names,history,cut,s):
    early=panel[panel.date.to_numpy('datetime64[D]')<s]
    axis=np.unique(early.date.to_numpy('datetime64[D]'))
    raw=queue711.quantized(early,axis,names)
    _,x=queue711.before(raw,np.array([len(axis)]))
    return issue(prefix(early,names,history,cut),x)


def mean_by_group(matrix,keys):
    days,ind,counts=np.unique(keys,return_inverse=True,return_counts=True)
    total=np.zeros((len(days),len(FIELDS)))
    np.add.at(total,ind,matrix)
    return days,total/counts[:,None]


def score(key,names,v,x,j,model):
    ready,pred=model
    valid=~np.isnat(v)
    stats=bounds(pred[valid],j[valid])
    days,means=mean_by_group(stats,v[valid])
    def describe(ok,data):
        return dict(pairs=ok.sum(),dates=len(np.unique(v[ok])),unknown_x=(x[ok]==2).sum(),
                    unknown_j=(~np.isin(j[ok],[1,2,4,8])).sum(),
                    **dict(zip(FIELDS,data.mean(0) if len(data) else [None]*len(FIELDS))))
    info=dict(**key,active=int(ready),requests=x.size,absent=int((~valid).sum()),
              forecast_sha=sha256(pred.astype('<f8').tobytes()).hexdigest(),
              pair_sha=sha256(np.stack((x[valid],j[valid]),-1).astype('u1').tobytes()).hexdigest(),
              **describe(valid,means))
    ix=np.nonzero(valid)[1]
    pername=[dict(**key,ticker=name,**describe(valid&(np.arange(17)==i),stats[ix==i]))
             for i,name in enumerate(names)]
    def wins(r):
        return r['pairs'] and min(r['qp_lo'],r['gp_lo'])>1.e-10
    info['names']=sum(int(wins(r)) for r in pername)
    info['win']=int(ready and wins(info))
    detail=[dict(**key,date=str(t),**dict(zip(FIELDS[6:],a[6:]))) for t,a in zip(days,means)]
    return info,pername,detail
