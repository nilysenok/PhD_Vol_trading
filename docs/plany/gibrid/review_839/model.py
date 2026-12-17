"""Independent839 design/unpack/issue. No reader, optimizer or primary helper."""
import numpy as np

def design(a,head):
    ids=np.flatnonzero(a['active']);m=len(ids);take=np.flatnonzero(a['selected']);idx=a['train_i'][take]
    ni=np.bincount(idx,minlength=17);D=len(np.unique(a['train_s'][take]));w=np.array([D/(17*ni[j]) for j in idx])
    row=np.arange(m)[:,None];col=np.arange(1,m)[None,:];H=np.where(row<col,1.,np.where(row==col,-col,0.))/np.sqrt(col*(col+1))
    mu=np.full((17,2),np.nan);nu=np.full((17,3),np.nan)
    for j in ids:mu[j]=a['train_q'][take[idx==j]].mean(0);nu[j]=a['train_c'][take[idx==j]].mean(0)
    aa=3*m;kk=aa+m-1;dd=kk+3*(m-1);shared=dd+(2*(m-1) if head=='S' else 0);X=np.zeros((len(take),shared+6))
    for t,p in enumerate(take):
        j=idx[t];local=int(np.flatnonzero(ids==j)[0]);X[t,3*local:3*local+3]=a['train_z'][p];X[t,aa:kk]=H[local]
        X[t,kk:dd]=np.outer(H[local],a['train_c'][p]-nu[j]).ravel()
        if head=='S':X[t,dd:shared]=np.outer(H[local],(a['train_q'][p]-mu[j])/2).ravel()
    X[:,shared:]=np.column_stack([np.ones(len(take)),a['train_c'][take],a['train_q'][take]])
    return dict(x=X,weights=w,pen=np.r_[np.full(shared,22/17),np.full(6,22.)],ids=ids,mu=mu,nu=nu,helmert=H,offsets=np.array([aa,kk,dd,shared]),D=D)

def unpack(beta,spec,head):
    b=np.asarray([float(v) for v in beta]);ids=spec['ids'];H=spec['helmert'];aa,kk,dd,shared=spec['offsets']
    p=dict(beta=np.zeros((17,3)),intercept=np.zeros(17),calendar=np.zeros((17,3)),delta=np.zeros((17,2)),shared=b[shared:],mu=spec['mu'],nu=spec['nu'])
    p['beta'][ids]=b[:aa].reshape(-1,3);p['intercept'][ids]=np.sum(H*b[aa:kk],axis=1)
    p['calendar'][ids]=np.einsum('ir,rj->ij',H,b[kk:dd].reshape(-1,3),optimize=False)
    if head=='S':p['delta'][ids]=np.einsum('ir,rj->ij',H,b[dd:shared].reshape(-1,2),optimize=False)
    return p

def predict(a,p):
    parent=a['query_LJ'];out=np.broadcast_to(parent,(2,*parent.shape)).copy();raw=np.full(out.shape,np.nan);private=np.full(out.shape,np.nan)
    cr=a['query_source_known'][:,None]&(a['query_pathreason']==0)&np.isfinite(parent)&(parent>0)
    pr=cr&a['active'][None,:]&a['query_valid']&np.isfinite(a['query_z']).all(2);ready=(pr|(cr&~a['active'][None,:]))&(int(a['m'])>=9)
    structural=np.full(parent.shape,np.nan)
    for t,j in zip(*np.where(ready)):
        common=np.sum(np.r_[1.,a['query_c'][t],a['query_q'][t]]*p['shared'])
        for k,q in enumerate([a['query_q'][t],a['q0']]):
            value=0.
            if a['active'][j]:
                value=np.sum(a['query_z'][t,j]*p['beta'][j])+p['intercept'][j]+np.sum((a['query_c'][t]-p['nu'][j])*p['calendar'][j])+np.sum((q-p['mu'][j])*p['delta'][j])/2
            raw[k,t,j]=common+value;private[k,t,j]=value;out[k,t,j]=parent[t,j]*np.exp(np.clip(raw[k,t,j],-.5,.5))
        structural[t,j]=np.sum(p['delta'][j]*(a['query_q'][t]-a['q0']))/2 if a['active'][j] else 0.
    return out,dict(uncapped=raw,capped=np.clip(raw,-.5,.5),private_component=private,structural_delta_contrast=structural,
       common_ready=cr,private_ready=pr,eligible=ready,common_only=ready&~a['active'][None,:],fallback=~ready)
