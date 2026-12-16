"""K831: full strongly convex profile fit with a Frank-Wolfe certificate."""
import numpy as np
from scipy.optimize import minimize,root
from .queue824 import center,transform,issue,RULES


def problem(x,i,r,v,active):
    use=active[i]
    _,group=np.unique(v,return_inverse=True)
    count=np.bincount(group,weights=use.astype(int))
    use&=count[group]>=10
    x=x[use];i=i[use];r=r[use];group=group[use]
    _,group=np.unique(group,return_inverse=True)
    m=np.bincount(group);base=np.bincount(group,weights=r)
    def evaluate(beta):
        a=(x*beta[i]).sum(1)
        high=np.full(len(m),-np.inf)
        logw=np.log(r)-a
        np.maximum.at(high,group,logw)
        exp=np.exp(logw-high[group]);total=np.bincount(group,weights=exp)
        probability=exp/total[group]
        loss=float((m*(high+np.log(total)-np.log(base))).sum()+a.sum()+11*(beta*beta).sum())
        grad=22*beta.copy()
        np.add.at(grad,i,x*(1-m[group]*probability)[:,None])
        return loss,grad
    return evaluate,int(len(m)),np.bincount(i,minlength=17)


def certificate(beta,grad,active):
    assert np.isfinite(beta).all() and (abs(beta).sum(1)<=.5+1e-10).all()
    assert (beta[~active]==0).all()
    return float((grad[active]*beta[active]).sum()+.5*abs(grad[active]).max(1).sum())


def fit(x,i,r,v,active):
    evaluate,groups,counts=problem(x,i,r,v,active)
    beta=np.zeros((17,3))
    if groups and active.any():
        ids=np.flatnonzero(active);n=len(ids)
        def unpack(z):
            b=np.zeros((17,3));b[ids]=z[:3*n].reshape(n,3)-z[3*n:].reshape(n,3)
            return b
        def f(z):
            loss,grad=evaluate(unpack(z));g=grad[ids].ravel()
            return loss,np.r_[g,-g]
        matrix=np.zeros((n,6*n))
        for k in range(n):
            matrix[k,3*k:3*k+3]=1
            matrix[k,3*n+3*k:3*n+3*k+3]=1
        constraints={'type':'ineq','fun':lambda z:.5-(matrix*z).sum(1),'jac':lambda z:-matrix}
        result=minimize(f,np.zeros(6*n),jac=True,method='SLSQP',bounds=[(0.,.5)]*(6*n),
                        constraints=constraints,options={'ftol':1e-13,'maxiter':2000})
        beta=unpack(result.x)
        if abs(beta).sum(1).max()<.5-1e-5:
            def gradient(z):
                b=np.zeros((17,3));b[ids]=z.reshape(n,3)
                return evaluate(b)[1][ids].ravel()
            polished=root(gradient,beta[ids].ravel(),tol=1e-11)
            b=np.zeros((17,3));b[ids]=polished.x.reshape(n,3)
            if (abs(b).sum(1)<=.5).all() and np.linalg.norm(gradient(polished.x),np.inf)<np.linalg.norm(gradient(beta[ids].ravel()),np.inf):
                beta=b
        # Remove only roundoff-sized feasibility excess before certification.
        beta/=np.maximum(1.,abs(beta).sum(1)/.5)[:,None]
    loss,grad=evaluate(beta)
    gap=certificate(beta,grad,active)
    assert gap>=-1e-8 and gap<=1e-6*max(1.,abs(loss)),(loss,gap)
    # fit824 signature: curvature, coefficients, counts, groups, loss, upper bound.
    return np.full(17,22.),beta,counts,groups,loss,max(0.,gap)
