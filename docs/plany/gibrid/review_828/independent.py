"""Independent convex profile solver: beta coordinates and 8 sign facets."""
import itertools
import numpy as np
from scipy.optimize import minimize, LinearConstraint, root
from scipy.special import logsumexp,softmax


def objective(beta,x,issuer,r,dates):
    b=beta.reshape(17,3)
    value=11*np.sum(b*b);gradient=22*b.copy()
    for day in np.unique(dates):
        z=dates==day
        if z.sum()<10:continue
        a=np.sum(x[z]*b[issuer[z]],axis=1)
        lr=np.log(r[z]);w=softmax(lr-a)
        value+=len(a)*(logsumexp(lr-a)-logsumexp(lr))+a.sum()
        for j,point,coefficient in zip(issuer[z],x[z],1-len(a)*w):
            gradient[j]+=point*coefficient
    return value,gradient.ravel()


def solve(x,issuer,r,dates,active,start=None):
    use=active[issuer]
    x,issuer,r,dates=x[use],issuer[use],r[use],dates[use]
    _,group=np.unique(dates,return_inverse=True)
    sizes=np.bincount(group);supported=sizes[group]>=10
    x,issuer,r,dates=x[supported],issuer[supported],r[supported],dates[supported]
    _,group=np.unique(dates,return_inverse=True);sizes=np.bincount(group)
    weights=r/np.bincount(group,weights=r)[group] if len(r) else r
    def fun(z):
        beta=z.reshape(17,3);step=np.sum(x*beta[issuer],axis=1)
        tilted=weights*np.exp(-step);total=np.bincount(group,weights=tilted)
        value=float(np.dot(sizes,np.log(total))+sum(step)+11*np.sum(beta**2))
        residual=1-sizes[group]*tilted/total[group]
        gradient=np.column_stack([np.bincount(issuer,weights=x[:,k]*residual,minlength=17) for k in range(3)])+22*beta
        return value,gradient.ravel()
    # Fixed zeros through bounds, L1 balls as their eight signed facets.
    signs=np.array(list(itertools.product((-1.,1.),repeat=3)))
    facets=np.zeros((17*8,51))
    for j in range(17):facets[j*8:(j+1)*8,j*3:(j+1)*3]=signs
    bounds=[(None,None) if active[j] else (0.,0.) for j in range(17) for _ in range(3)]
    beta0=np.zeros(51) if start is None else np.asarray(start).ravel()
    answer=minimize(fun,beta0,jac=True,method='SLSQP',bounds=bounds,
        constraints=LinearConstraint(facets,-np.inf,.5),
        options=dict(ftol=1e-13,maxiter=2000))
    b=answer.x.reshape(17,3)
    if active.any() and np.max(abs(b).sum(1))<.5-1e-5:
        b,_,_=interior_root(x,issuer,r,dates,active,b)
    value,g=fun(b.ravel());g=g.reshape(17,3)
    gap=float(np.sum(g[active]*b[active])+.5*np.sum(np.max(abs(g[active]),axis=1))) if active.any() else 0.
    assert np.max(abs(b).sum(1))<=.5+1e-10
    assert np.max(abs(b[~active]),initial=0.)<=1e-12
    assert -1e-9<=gap<=1e-6*max(1.,abs(value)),(answer.message,value,gap)
    return b,value,gap


def synthetic():
    issuer=np.tile(np.arange(17),3);dates=np.repeat(np.arange(3),17)
    rng=np.random.default_rng(42);x=rng.uniform(-1,1,(51,3));r=np.exp(rng.normal(0,.3,51))
    b,value,gap=solve(x,issuer,r,dates,np.ones(17,bool))
    b2,value2,gap2=solve(x,issuer,r*7,dates,np.ones(17,bool))
    np.testing.assert_allclose(b,b2,atol=1e-7,rtol=1e-7)
    np.testing.assert_allclose(value,value2,atol=1e-10)
    # Independent finite difference gradient around a feasible interior point.
    v,g=objective(b.ravel(),x,issuer,r,dates)
    for j in range(51):
        plus=b.ravel().copy();minus=plus.copy();plus[j]+=1e-6;minus[j]-=1e-6
        fd=(objective(plus,x,issuer,r,dates)[0]-objective(minus,x,issuer,r,dates)[0])/2e-6
        np.testing.assert_allclose(fd,g[j],atol=2e-8,rtol=2e-8)
    b,v,g=solve(x,issuer,np.ones(51),dates,np.ones(17,bool))
    np.testing.assert_allclose(b,0,atol=1e-12)
    print('independent828 synthetic PASS')


def interior_root(x,issuer,r,dates,active,start):
    use=active[issuer]
    x,issuer,r,dates=x[use],issuer[use],r[use],dates[use]
    ids=np.flatnonzero(active)
    def unpack(z):
        b=np.zeros((17,3));b[ids]=z.reshape(-1,3)
        return b
    def fun(z):return objective(unpack(z).ravel(),x,issuer,r,dates)[1].reshape(17,3)[ids].ravel()
    def jac(z):
        b=unpack(z);h=22*np.eye(3*len(ids));lookup={j:k for k,j in enumerate(ids)}
        for day in np.unique(dates):
            at=dates==day
            if at.sum()<10:continue
            points=x[at];ii=issuer[at]
            w=softmax(np.log(r[at])-np.sum(points*b[ii],axis=1))
            design=np.zeros((len(ii),len(ids)*3))
            for row,(j,point) in enumerate(zip(ii,points)):
                k=lookup[j];design[row,k*3:k*3+3]=point
            mean=np.sum(design*w[:,None],axis=0)
            h+=len(ii)*(np.einsum('n,ni,nj->ij',w,design,design)-np.outer(mean,mean))
        return h
    answer=root(fun,start[ids].ravel(),jac=jac,tol=1e-11)
    b=unpack(answer.x);grad=fun(answer.x)
    assert np.max(abs(grad))<1e-10
    assert np.max(abs(b).sum(1))<.5
    return b,objective(b.ravel(),x,issuer,r,dates)[0],float(np.max(abs(grad)))


if __name__=='__main__':synthetic()
