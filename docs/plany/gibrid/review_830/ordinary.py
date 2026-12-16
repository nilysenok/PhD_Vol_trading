"""Independent epigraph solver for ordinary QLIKE correction."""
import numpy as np
from scipy.optimize import minimize,root,LinearConstraint


def objective(beta,x,r):
    step=np.einsum('ij,j->i',x,beta)
    residual=r*np.exp(-step)
    value=float(np.sum(residual-r+step)+11*np.dot(beta,beta))
    gradient=np.einsum('ij,i->j',x,1-residual)+22*beta
    return value,gradient


def solve(x,r):
    p=x.shape[1]
    def fun(z):
        value,g=objective(z[:p],x,r)
        return value,np.r_[g,np.zeros(p)]
    # beta_j<=u_j, -beta_j<=u_j, sum u_j<=.5.
    mat=np.vstack([np.c_[np.eye(p),-np.eye(p)],np.c_[-np.eye(p),-np.eye(p)],np.r_[np.zeros(p),np.ones(p)][None,:]])
    upper=np.r_[np.zeros(2*p),.5]
    answer=minimize(fun,np.zeros(2*p),jac=True,method='SLSQP',
        constraints=LinearConstraint(mat,-np.inf,upper),
        options=dict(ftol=1e-13,maxiter=1500))
    beta=answer.x[:p]
    _,initial_g=objective(beta,x,r)
    initial_gap=float(np.dot(initial_g,beta)+.5*max(abs(initial_g)))
    if initial_gap>1e-6:
        answer=minimize(fun,np.r_[beta,abs(beta)],jac=True,method='SLSQP',
            constraints=LinearConstraint(mat,-np.inf,upper),
            options=dict(ftol=1e-15,maxiter=1500))
        beta=answer.x[:p]
    if sum(abs(beta))<.5-1e-5:
        def jac(b):
            weights=r*np.exp(-np.einsum('ij,j->i',x,b))
            return np.einsum('i,ij,ik->jk',weights,x,x)+22*np.eye(p)
        polished=root(lambda b:objective(b,x,r)[1],beta,jac=jac,tol=1e-11).x
        if sum(abs(polished))<=.5:beta=polished
    value,g=objective(beta,x,r);gap=float(np.dot(g,beta)+.5*max(abs(g)))
    assert sum(abs(beta))<=.5+1e-10
    assert -1e-8<=gap<=1e-6*max(1.,abs(value)),(answer.message,value,gap)
    return beta,value,max(0.,gap)


def synthetic():
    rng=np.random.default_rng(42);x=rng.uniform(-1,1,(70,18));r=rng.uniform(.3,2,70)
    b,value,gap=solve(x,r)
    val,g=objective(b,x,r)
    for k in range(18):
        high=b.copy();low=b.copy();high[k]+=1e-6;low[k]-=1e-6
        fd=(objective(high,x,r)[0]-objective(low,x,r)[0])/2e-6
        np.testing.assert_allclose(fd,g[k],atol=2e-8,rtol=2e-8)
    b,val,gap=solve(x,np.ones(70));np.testing.assert_allclose(b,0,atol=1e-12)
    print('independent ordinary830 synthetic PASS')


if __name__=='__main__':synthetic()
