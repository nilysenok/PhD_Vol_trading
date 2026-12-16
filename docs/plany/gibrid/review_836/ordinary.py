"""Independent unconstrained ordinary ridge solver; synthetic use before card."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize,root


def objective(beta,x,r):
    step=np.einsum('ij,j->i',x,beta)
    tilted=r*np.exp(-step)
    delta=float(np.sum(r*np.expm1(-step)+step)+11*np.sum(beta**2))
    gradient=np.einsum('ij,i->j',x,1-tilted)+22*beta
    hessian=np.einsum('ni,nj,n->ij',x,x,tilted)+22*np.eye(x.shape[1])
    return delta,gradient,hessian


def solve(x,r):
    if not(np.isfinite(x).all() and np.isfinite(r).all() and (r>0).all()):raise ValueError('ordinary input')
    def fun(b):return objective(b,x,r)[0]
    def jac(b):return objective(b,x,r)[1]
    def hess(b):return objective(b,x,r)[2]
    refined=root(jac,np.zeros(x.shape[1]),jac=hess,tol=1e-12)
    message=refined.message
    if not np.isfinite(refined.x).all() or np.max(abs(jac(refined.x)))>1e-11:
        answer=minimize(fun,np.zeros(x.shape[1]),method='trust-exact',jac=jac,hess=hess,
            options=dict(gtol=1e-12,maxiter=500))
        refined=root(jac,answer.x,jac=hess,tol=1e-12);message=answer.message
    beta=refined.x
    for _ in range(8):
        value,g,H=objective(beta,x,r)
        if np.max(abs(g))<=1e-12:break
        candidate=beta-np.linalg.solve(H,g)
        if np.max(abs(jac(candidate)))>=np.max(abs(g)):break
        beta=candidate
    value,g,H=objective(beta,x,r)
    assert np.isfinite(beta).all() and np.max(abs(g))<=1e-11,(message,np.max(abs(g)))
    return beta,value,float(np.max(abs(g)))


def synthetic():
    rng=np.random.default_rng(836);x=np.column_stack([np.ones(100),rng.uniform(-1,1,(100,10))]);r=np.exp(rng.normal(0,.3,100))
    beta,value,residual=solve(x,r)
    _,g,H=objective(beta,x,r)
    for j in range(len(beta)):
        a=beta.copy();b=beta.copy();a[j]+=1e-6;b[j]-=1e-6
        fd=(objective(a,x,r)[0]-objective(b,x,r)[0])/2e-6
        np.testing.assert_allclose(fd,g[j],atol=2e-8,rtol=2e-8)
        hg=(objective(a,x,r)[1]-objective(b,x,r)[1])/2e-6
        np.testing.assert_allclose(hg,H[:,j],atol=2e-8,rtol=2e-8)
    assert np.linalg.eigvalsh(H).min()>=22-1e-12
    zero,_,_=solve(x,np.ones(100));np.testing.assert_allclose(zero,0,atol=1e-12)
    # Ridge does not impose an L1 ball; the output cap is applied separately.
    large,_,_=solve(np.ones((100,1)),np.full(100,10.))
    assert large[0]>.5
    capped=np.exp(np.clip(large[0],-.5,.5));np.testing.assert_allclose(capped,np.exp(.5))
    result=dict(passed=True,gradient_coordinates=len(beta),hessian_columns=len(beta),minimum_hessian_eigenvalue=float(np.linalg.eigvalsh(H).min()),max_gradient=residual,cap_is_postprocessor=True,synthetic_only=True)
    Path(__file__).with_name('ordinary_synthetic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':synthetic()
