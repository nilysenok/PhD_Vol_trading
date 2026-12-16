"""K833 ordinary QLIKE is separable over names; certify each L1 ball."""
import numpy as np
from scipy.optimize import minimize,root


def personal(x,r):
    p=x.shape[1]
    def evaluate(beta):
        a=(x*beta).sum(1);w=r*np.exp(-a)
        loss=float(np.sum(r*np.expm1(-a)+a)+11*(beta*beta).sum())
        grad=np.sum(x*(1-w)[:,None],axis=0)+22*beta
        return loss,grad
    def hessian(beta):
        w=r*np.exp(-(x*beta).sum(1))
        return np.einsum('ni,nj,n->ij',x,x,w)+22*np.eye(p)
    def split(z):return evaluate(z[:p]-z[p:])
    def fun(z):
        loss,g=split(z);return loss,np.r_[g,-g]
    constraint={'type':'ineq','fun':lambda z:.5-z.sum(),
                'jac':lambda z:-np.ones(2*p)}
    result=minimize(fun,np.zeros(2*p),jac=True,method='SLSQP',bounds=[(0.,.5)]*(2*p),
                    constraints=constraint,options={'ftol':1e-13,'maxiter':1000})
    beta=result.x[:p]-result.x[p:]
    if abs(beta).sum()<.5-1e-5:
        refined=root(lambda b:evaluate(b)[1],beta,jac=hessian,tol=1e-11)
        b=refined.x
        if abs(b).sum()<=.5 and np.linalg.norm(evaluate(b)[1],np.inf)<np.linalg.norm(evaluate(beta)[1],np.inf):beta=b
    beta/=max(1.,abs(beta).sum()/.5)
    loss,g=evaluate(beta)
    gap=float((g*beta).sum()+.5*abs(g).max())
    assert np.isfinite(beta).all() and abs(beta).sum()<=.5+1e-10
    assert -1e-8<=gap<=1e-6*max(1.,abs(loss)),(loss,gap)
    return beta,loss,max(0.,gap)


def fit(x,i,r):
    if not(np.isfinite(x).all() and np.isfinite(r).all() and (r>0).all()):raise ValueError('ordinary input')
    beta=np.zeros((17,x.shape[1]));values=[]
    for j in range(17):
        use=i==j
        if use.sum()<22:
            values.append(dict(ticker=j,n=int(use.sum()),loss=0.,gap=0.,active=0))
            continue
        beta[j],loss,gap=personal(x[use],r[use])
        values.append(dict(ticker=j,n=int(use.sum()),loss=loss,gap=gap,active=1))
    return beta,values
