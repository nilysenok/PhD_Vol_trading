"""Independent native source kernels: NumPy geometry and brentq ESS matching."""
import numpy as np
from scipy.optimize import brentq

def ess(w):
    return float(w.sum()**2/np.sum(w*w)) if np.any(w) else 0.

def one(z,c,q,zq,cq,qq,q0,rho):
    dn=np.mean((z-zq)**2,axis=1);da=dn+np.mean((c-cq)**2,axis=1)
    dv=da+np.mean((q-qq)**2,axis=1);dk=da+np.mean((q-q0)**2,axis=1)
    wn,wa,wv,wk=(np.exp(-d/2) for d in (dn,da,dv,dk))
    shift=da-da.min();target=ess(wv);n=len(da);ties=int((shift<=1.e-12).sum())
    if target<ties-1.e-8 or target>n+1.e-8:return None,0.
    if abs(target-n)<=1.e-8:wm=np.full(n,wv.sum()/n);temp=0.
    else:
        def unscaled(t):return np.exp(-t*shift)
        high=1.
        while ess(unscaled(high))>target and high<2**40:high*=2
        if ess(unscaled(high))>target+1.e-8:return None,high
        temp=high if ess(unscaled(high))>target else brentq(lambda t:ess(unscaled(t))-target,0,high,xtol=1.e-13)
        wm=unscaled(temp);wm*=wv.sum()/wm.sum()
    weights=np.array([wn,wa,wv,wm,wk]);scores=np.array([ess(w) for w in weights])
    assert abs(scores[3]-target)<=1.e-8
    mu=(22+np.sum(weights*rho,axis=1))/(22+weights.sum(1))
    return dict(ess=scores,mass=weights.sum(1),mu=mu,capped=abs(np.log(mu))>.5),temp

def issue(z,c,q,zq,cq,qq,q0,rho,dates,vintages,parent,valid):
    n=len(rho);t=len(parent)
    assert len(np.unique(dates))==n
    forecasts=np.broadcast_to(parent,(5,t)).copy();stats=np.full((t,12),np.nan);stats[:,10:]=0
    stats[:,7:10]=(n,len(np.unique(vintages)),len(np.unique(q,axis=0)))
    mass=np.full((5,t),np.nan);mu=mass.copy();cap=np.zeros((5,t),bool);known=np.zeros(t,bool)
    if n<22 or len(np.unique(vintages))<4 or len(np.unique(q,axis=0))<3:
        return forecasts,stats,mass,mu,cap,known
    for k in np.flatnonzero(valid):
        a,temp=one(z,c,q,zq[k],cq[k],qq[k],q0,rho);stats[k,5]=temp
        if a is None:continue
        stats[k,:5]=a['ess'];stats[k,6]=a['mass'][2];mass[:,k]=a['mass'];known[k]=True
        if min(a['ess'])<22-1.e-10:continue
        mu[:,k]=a['mu'];cap[:,k]=a['capped'];stats[k,10:]=(1,cap[:,k].sum())
        forecasts[:,k]=parent[k]*np.exp(np.clip(np.log(a['mu']),-.5,.5))
    return forecasts,stats,mass,mu,cap,known
