"""Independent weighted ordinary ridge: analytic algebra and root-first solver."""
import numpy as np
from scipy.optimize import root,minimize

def objective(x,rho,weight,penalty,beta):
    shift=np.sum(x*beta,axis=1);ratio=rho*np.exp(-shift)
    delta=float(np.sum(weight*(rho*np.expm1(-shift)+shift))+.5*np.sum(penalty*beta**2))
    grad=np.sum(x*(weight*(1-ratio))[:,None],axis=0)+penalty*beta
    hessian=np.einsum('ni,nj,n->ij',x,x,weight*ratio)+np.diag(penalty)
    return delta,grad,hessian

def solve(x,rho,weight,penalty):
    x=np.asarray(x,float);rho=np.asarray(rho,float);weight=np.asarray(weight,float);penalty=np.asarray(penalty,float)
    assert np.isfinite(x).all() and np.isfinite(rho).all() and (rho>0).all()
    assert np.isfinite(weight).all() and (weight>0).all() and (penalty>0).all()
    fn=lambda beta:objective(x,rho,weight,penalty,beta)
    fit=root(lambda b:fn(b)[1],np.zeros(x.shape[1]),jac=lambda b:fn(b)[2],method='hybr',options={'xtol':1.e-11})
    beta=fit.x;value,g,H=fn(beta)
    if max(abs(g),default=0)>1.e-12:
        alternative=minimize(lambda b:fn(b)[0],np.zeros(x.shape[1]),jac=lambda b:fn(b)[1],hess=lambda b:fn(b)[2],
            method='trust-exact',options={'gtol':1.e-12,'maxiter':500})
        fit=root(lambda b:fn(b)[1],alternative.x,jac=lambda b:fn(b)[2],method='hybr',options={'xtol':1.e-11})
        if max(abs(fn(fit.x)[1]),default=0)<max(abs(g),default=0):beta=fit.x
    for _ in range(5):
        value,g,H=fn(beta)
        if max(abs(g),default=0)<=1.e-14:break
        candidate=beta-np.linalg.solve(H,g)
        if max(abs(fn(candidate)[1]),default=0)>=max(abs(g),default=0):break
        beta=candidate
    value,g,H=fn(beta);assert max(abs(g),default=0)<=1.e-11
    assert np.linalg.eigvalsh(H).min()>=penalty.min()-1.e-10
    return beta,dict(delta=value,gradient_inf=float(max(abs(g),default=0)),strong_convexity=float(penalty.min()))

def design(z,c,q,idx,origins,ids,head):
    ids=np.asarray(ids,int);n=len(idx);shared={'N':1,'A':4,'V':6}[head]
    use=np.isin(idx,ids);selected=np.flatnonzero(use);D=len(np.unique(origins[selected]))
    x=np.zeros((len(selected),3*len(ids)+shared));count=np.bincount(idx,minlength=17)
    for k,j in enumerate(ids):
        rows=np.flatnonzero(idx[selected]==j);x[rows,3*k:3*k+3]=z[selected[rows]]
    x[:,3*len(ids)]=1
    if shared>=4:x[:,3*len(ids)+1:3*len(ids)+4]=c[selected]
    if shared==6:x[:,-2:]=q[selected]
    w=np.array([D/(17*count[j]) for j in idx[selected]])
    penalty=np.r_[np.full(3*len(ids),22/17),np.full(shared,22.)]
    return selected,x,w,penalty,D
