"""Independent fixed-forecast attribution algebra; no reader or new forecast."""
import numpy as np

def profile(w,r,q,b):
    W=float(w.sum());R=float(np.sum(w*r)/W);Q=float(np.sum(w*q)/W)
    prof=float(np.sum(w*np.log((r/R)/(q/Q))))
    scale=W*(Q-R-np.log(Q/R));ordinary=float(np.sum(w*(q-r+b)))
    np.testing.assert_allclose(ordinary,prof+scale,atol=1.e-12,rtol=0)
    return dict(W=W,n=len(w),ordinary=ordinary,profile=prof,scale=scale)

def total_profile(y,F,G,w,valid):
    out=dict(ordinary=0.,profile=0.,scale=0.)
    for k in range(len(y)):
        take=valid[k]
        if not take.any():continue
        piece=profile(w[k,take],y[k,take]/F[k,take],y[k,take]/G[k,take],np.log(G[k,take]/F[k,take]))
        for key in out:out[key]+=piece[key]
    return out

def components(a,k):
    a={key:a[key] for key in ('eligible','query_q','q0','query_c','beta_shared','active','query_z','beta_private')}
    eligible=a['eligible'];model=min(k,2);shared=np.zeros(eligible.shape);personal=np.zeros(eligible.shape)
    for t in range(len(eligible)):
        use=np.flatnonzero(eligible[t])
        if not len(use):continue
        q=a['q0'] if k==3 else a['query_q'][t]
        basis=np.r_[1.,a['query_c'][t],q];width=(1,4,6,6)[k]
        shared[t,use]=np.sum(basis[:width]*a['beta_shared'][model,:width])
        for j in use:
            if a['active'][j]:personal[t,j]=np.sum(a['query_z'][t,j]*a['beta_private'][model,j])
    return shared,personal
