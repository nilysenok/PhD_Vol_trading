"""Own head geometry/objective/optimizer. No primary math imports or readers."""
from collections import Counter
import math
import mpmath as mp
import numpy as np
from scipy.optimize import root,minimize


def helmert(m):
    out=np.zeros((m,m-1))
    for j in range(m-1):
        factor=math.sqrt((j+1)*(j+2))
        for i in range(j+1):out[i,j]=1/factor
        out[j+1,j]=-(j+1)/factor
    return out


def design(index,origin,x,rule):
    count=Counter(map(int,index));ids=sorted(i for i,n in count.items() if n>=22)
    if len(ids)<9:raise ValueError('HEAD_COLD')
    take=np.array([j for j,i in enumerate(index) if i in ids]);H=helmert(len(ids))
    D=len(set(origin[j] for j in take));width={'C':1,'H':2,'S':3}[rule]
    X=np.array([list(H[ids.index(index[j])])+[1.]+list(x[j,:width]) for j in take])
    w=np.array([D/(17*count[index[j]]) for j in take])
    pen=np.r_[np.full(len(ids)-1,22/17),np.full(1+width,22.)]
    return dict(x=X,weights=w,pen=pen,take=take,ids=np.array(ids),D=D,helmert=H,rule=rule)


def rank(c,h,s):
    W=np.sqrt(s['weights'])[:,None]
    matrices=[spec['x']*W for spec in (c,h,s)]
    full=np.linalg.svd(matrices[-1],compute_uv=False)
    reference=full[0];tau=reference*1e-12
    residuals=[];ranks=[];nuisance=[]
    for old,new in zip(matrices[:-1],matrices[1:]):
        u,spectrum,_=np.linalg.svd(old,full_matrices=False)
        nuisance.append(spectrum)
        basis=u[:,spectrum>tau]
        projected=np.zeros((len(old),1))
        for col in basis.T:
            projected[:,0]+=col*math.fsum(col*new[:,-1])
        residual=new[:,-1:]-projected
        sig=np.linalg.svd(residual,compute_uv=False);residuals.append(sig)
        ranks.append(sum(sig>tau))
    return dict(passed=ranks==[1,1],ranks=np.array(ranks),reference=reference,tau=tau,residuals=residuals,
        full_spectrum=full,nuisance=nuisance)


def moments(X,r,w,pen,beta):
    eta=np.einsum('np,p->n',X,beta,optimize=False)
    t=r*np.exp(-eta);tw=w*t
    value=math.fsum(w*(t-r+eta))+.5*math.fsum(pen*beta*beta)
    gradient=np.einsum('np,n->p',X,w*(1-t),optimize=False)+pen*beta
    H=np.einsum('np,n,nq->pq',X,tw,X,optimize=False)+np.diag(pen)
    return value,gradient,H


def mp_gradient(X,r,w,pen,beta):
    with mp.workdps(55):
        b=[mp.mpf(str(z)) for z in beta]
        g=[mp.mpf(float(pen[j]))*b[j] for j in range(len(b))]
        for row,y,mass in zip(X,r,w):
            xx=[mp.mpf(float(z)) for z in row]
            eta=mp.fsum(a*z for a,z in zip(xx,b))
            error=mp.mpf(float(mass))*(1-mp.mpf(float(y))*mp.exp(-eta))
            for j in range(len(b)):g[j]+=xx[j]*error
        return g


def solve(X,r,w,pen):
    begin=np.zeros(X.shape[1])
    candidate=root(lambda b:moments(X,r,w,pen,b)[1],begin,
                   jac=lambda b:moments(X,r,w,pen,b)[2],method='hybr',options={'xtol':1e-11})
    beta=candidate.x
    if abs(moments(X,r,w,pen,beta)[1]).max()>1e-8:
        result=minimize(lambda b:moments(X,r,w,pen,b)[0],beta,
            jac=lambda b:moments(X,r,w,pen,b)[1],hess=lambda b:moments(X,r,w,pen,b)[2],
            method='trust-exact',options={'gtol':1e-10,'maxiter':200})
        beta=result.x
    with mp.workdps(55):
        precise=[mp.mpf(float(z)) for z in beta]
        for _ in range(12):
            g=mp_gradient(X,r,w,pen,precise)
            if max(abs(x) for x in g)<mp.mpf('1e-30'):break
            H=moments(X,r,w,pen,np.array(precise,float))[2]
            step=np.linalg.solve(H,np.array(g,float))
            precise=[b-mp.mpf(float(d)) for b,d in zip(precise,step)]
        assert max(abs(x) for x in mp_gradient(X,r,w,pen,precise))<mp.mpf('1e-20')
        return tuple(mp.nstr(x,55) for x in precise)
