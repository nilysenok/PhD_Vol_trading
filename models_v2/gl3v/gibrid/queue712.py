"""K715. Conditional transitions on the fixed 16-peer panel."""
import numpy as np
from hashlib import sha256
from . import queue687,queue711

FIELDS='qlo qhi plo phi rlo rhi qp_lo qp_hi qr_lo qr_hi rp_lo rp_hi price'.split()


def fit(v,x,z):
    if not v.shape==x.shape==z.shape or v.shape[1]!=17:
        raise ValueError('fit shape')
    m=(~np.isnat(v))&(x!=2)&(z!=2)
    if np.any((x[m]>1)|(z[m]>1)):
        raise ValueError('codes')
    n=m.sum(0)
    k=(m&(z==1)).sum(0)
    ready=(m.any(1).sum()>=22 and len(np.unique(v[m]))>=22 and n.min()>0 and
           all(len(np.unique(v[m&(w==j)]))>=2 for w in (x,z) for j in (0,1)))
    q=(k+22*(k.sum()/n.sum()))/(n+22) if ready else np.full(17,.5)
    counts=np.stack([(m&(x==j)).sum(0) for j in (0,1)])
    ones=np.stack([(m&(x==j)&(z==1)).sum(0) for j in (0,1)])
    p=(ones+22*q)/(counts+22)
    r=np.divide(ones,counts,out=np.broadcast_to(q,counts.shape).copy(),where=counts>0)
    if not ready:
        p.fill(.5)
        r.fill(.5)
    table=np.stack([np.broadcast_to(q,(3,17)),np.vstack((p,q)),np.vstack((r,q))],-1)
    if not (np.isfinite(table).all() and (table>=0).all() and (table<=1).all()):
        raise ValueError('probability')
    return bool(ready),counts,table


def issue(table,x):
    if x.shape[1]!=17 or (x>2).any() or (x<0).any():
        raise ValueError('input')
    return table[x,np.arange(17)]


def bounds(f,z):
    if not np.all(np.isin(z,[0,1,2])):
        raise ValueError('unknown code')
    a=np.where(z==2,0,z)
    b=np.where(z==2,1,z)
    q,p,r=f.T
    result=[]
    def pair(lo,hi):
        result.extend((np.minimum(lo,hi),np.maximum(lo,hi)))
    for u in (q,p,r):
        pair((u-a)**2,(u-b)**2)
    for u,w in ((q,p),(q,r),(r,p)):
        pair((u-w)*(u+w-2*a),(u-w)*(u+w-2*b))
    price=(p-q)**2
    adverse=np.where(p>=q,a,b)
    np.testing.assert_allclose(result[6],2*(adverse-q)*(p-q)-price,atol=2e-15,rtol=0.)
    return np.column_stack(result+[price])


def mean_by_group(matrix,keys):
    days,ind,counts=np.unique(keys,return_inverse=True,return_counts=True)
    total=np.zeros((len(days),len(FIELDS)))
    np.add.at(total,ind,matrix)
    return days,total/counts[:,None]


def score(key,names,v,x,z,model):
    ready,n,tab=model
    pred=issue(tab,x)
    valid=~np.isnat(v)
    stats=bounds(pred[valid],z[valid])
    days,means=mean_by_group(stats,v[valid])
    info=dict(**key,active=int(ready),requests=x.size,pairs=int(valid.sum()),
              absent=int((~valid).sum()),unknown_x=int((x[valid]==2).sum()),
              unknown_z=int((z[valid]==2).sum()),dates=len(days),
              forecast_sha=sha256(pred.astype('<f8').tobytes()).hexdigest(),
              pair_sha=sha256(np.stack((x[valid],z[valid]),-1).astype('u1').tobytes()).hexdigest())
    def aggregate(a):
        return dict(zip(FIELDS,a.mean(0) if len(a) else [None]*len(FIELDS)))
    info.update(aggregate(means))
    idx=np.nonzero(valid)[1]
    pername=[]
    for i,name in enumerate(names):
        data=stats[idx==i]
        pername.append(dict(**key,ticker=name,n0=n[0,i],n1=n[1,i],
                            shift=tab[1,i,1]-tab[0,i,1],pairs=len(data),**aggregate(data)))
    info['names']=sum(r['qp_lo'] is not None and r['qp_lo']>1.e-10 for r in pername)
    info['win']=int(ready and len(days)>0 and info['qp_lo']>1.e-10)
    detail=[dict(**key,date=str(t),qp_lo=a[6],qp_hi=a[7],price=a[12])
            for t,a in zip(days,means)]
    return info,pername,detail


def prefix(panel,names,s,cut):
    early=panel[panel.date.to_numpy('datetime64[D]')<cut]
    axis=np.unique(early.date.to_numpy('datetime64[D]'))
    raw=queue711.quantized(early,axis,names)
    h,x=queue711.before(raw,axis.searchsorted(s))
    v,_=queue687.calendar(early[['date','ticker']],names,s,cut,False)
    z=[queue711.labels(raw,axis,h,v[:,:,j]) for j in range(3)]
    return v,x,z


def train(panel,names,s,cut):
    v,x,z=prefix(panel,names,s,cut)
    return {(j,k):fit(v[:,:,j],x[:,:,k],z[j][:,:,k])
            for j in range(3) for k in range(1,4)}


def stripped(panel,names,history,cut,t):
    # The query itself is supplied externally, even if the first row was removed.
    early=panel[panel.date.to_numpy('datetime64[D]')<t]
    tab=train(early,names,history,cut)
    axis=np.unique(early.date.to_numpy('datetime64[D]'))
    raw=queue711.quantized(early,axis,names)
    _,x=queue711.before(raw,np.array([len(axis)]))
    return {jk:issue(model[2],x[:,:,jk[1]])[0] for jk,model in tab.items()}
