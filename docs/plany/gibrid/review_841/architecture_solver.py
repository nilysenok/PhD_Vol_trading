"""Independent original dense ordinary objective/minimum; no IO or basis code."""
from math import fsum
import numpy as np
import mpmath as mp
from scipy.optimize import root,minimize


def moments(X,rho,w,P,beta):
    eta=np.einsum('np,p->n',X,beta,optimize=False)
    t=rho*np.exp(-eta)
    Hpen=(P+P.T)/2
    pb=np.einsum('pq,q->p',Hpen,beta,optimize=False)
    value=fsum(w*(t-rho+eta))+.5*fsum(beta*pb)
    g=np.einsum('np,n->p',X,w*(1-t),optimize=False)+pb
    H=np.einsum('np,n,nq->pq',X,w*t,X,optimize=False)+Hpen
    return value,g,H


class ExactOriginal:
    def __init__(self,X,rho,w,P):
        with mp.workdps(55):
            self.p=len(P)
            self.rows=[[(j,mp.mpf(float(x))) for j,x in enumerate(row) if x!=0] for row in X]
            self.rho=[mp.mpf(float(x)) for x in rho];self.w=[mp.mpf(float(x)) for x in w]
            self.P=[[mp.mpf(float(P[j,k])) for k in range(self.p)] for j in range(self.p)]
    def evaluate(self,beta):
        with mp.workdps(55):
            b=[mp.mpf(str(x)) for x in beta]
            # This is the derivative of the declared ORIGINAL quadratic even
            # if supplied float entries have a tiny asymmetric roundoff.
            g=[mp.fsum((self.P[j][k]+self.P[k][j])*b[k]/2 for k in range(self.p)) for j in range(self.p)]
            penalty=mp.fsum(b[j]*g[j]/2 for j in range(self.p));value=penalty
            for row,r,w in zip(self.rows,self.rho,self.w):
                eta=mp.fsum(x*b[j] for j,x in row);value+=w*(r*mp.expm1(-eta)+eta)
                error=w*(1-r*mp.exp(-eta))
                for j,x in row:g[j]+=x*error
            return value,g,penalty


def solve(X,rho,w,P):
    X,rho,w,P=map(lambda a:np.asarray(a,float),(X,rho,w,P))
    assert X.shape==(len(rho),len(P)) and P.shape==(len(P),len(P)) and w.shape==rho.shape
    assert np.isfinite(X).all() and np.isfinite(P).all() and np.isfinite(rho).all() and np.isfinite(w).all() and (rho>0).all() and (w>0).all()
    symmetric=(P+P.T)/2
    np.linalg.cholesky(symmetric)
    start=np.zeros(len(P))
    candidate=root(lambda b:moments(X,rho,w,P,b)[1],start,
        jac=lambda b:moments(X,rho,w,P,b)[2],method='hybr',options={'xtol':1e-11})
    beta=candidate.x
    if max(abs(moments(X,rho,w,P,beta)[1]))>1e-8:
        trial=minimize(lambda b:moments(X,rho,w,P,b)[0],beta,
            jac=lambda b:moments(X,rho,w,P,b)[1],hess=lambda b:moments(X,rho,w,P,b)[2],
            method='trust-exact',options={'gtol':1e-10,'maxiter':200})
        beta=trial.x
    exact=ExactOriginal(X,rho,w,P)
    with mp.workdps(55):
        precise=[mp.mpf(float(x)) for x in beta]
        for _ in range(20):
            _,g,_=exact.evaluate(precise)
            if max(abs(x) for x in g)<mp.mpf('1e-28'):break
            H=moments(X,rho,w,P,np.array(precise,float))[2]
            delta=np.linalg.solve(H,np.array(g,float))
            precise=[b-mp.mpf(float(d)) for b,d in zip(precise,delta)]
        _,g,_=exact.evaluate(precise)
        assert max(abs(x) for x in g)<mp.mpf('1e-20')
        return tuple(mp.nstr(x,55) for x in precise)


def certify(strings,precision,X,rho,w,P):
    from decimal import Decimal
    if precision!=40:raise ValueError('CANONICAL_DECIMAL40_REQUIRED')
    values=[Decimal(str(v)) for v in strings]
    if not all(v.is_finite() and len(v.as_tuple().digits)<=40 and format(v,'E')==str(text) for v,text in zip(values,strings)):
        raise ValueError('NONCANONICAL_OR_NONFINITE_BETA')
    exact=ExactOriginal(X,rho,w,P)
    with mp.workdps(55):
        value,g,penalty=exact.evaluate([str(v) for v in values])
        norm=max(abs(v) for v in g)
        if norm>mp.mpf('1e-11'):raise ValueError('ORIGINAL_DENSE_GRADIENT_CERTIFICATE_FAIL')
        offset=mp.fsum(mp.mpf(float(a))*mp.mpf(float(b)) for a,b in zip(w,rho))
        return dict(original_delta=float(value),original_raw=float(value+offset),penalty=float(penalty),
            original_gradient_inf=float(norm),original_gradient_l2=float(mp.sqrt(mp.fsum(v*v for v in g))))
