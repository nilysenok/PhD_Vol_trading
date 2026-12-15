"""K573. Output-space QLIKE, rank safeguards and bounded common-centre scores."""
import numpy as np


def basis(z):
    u,s,vt = np.linalg.svd(z,full_matrices=False)
    use = s>1.e-10*max(1.,s.max(initial=0.))
    return u[:,use],s[use],vt[use]


def mv(a,b):
    return np.einsum('ij,j->i',a,b)


def coefficients(a,s,vt):
    return mv(vt.T,a/s)


def proj(z,x):
    u,s,vt = basis(z)
    a = coefficients(mv(u.T,x),s,vt)
    q = x-mv(z,a)
    valid = np.linalg.norm(q)>1.e-10*max(1.,np.linalg.norm(x))
    return vt,a,q,bool(valid)


def unsupported(z,vt):
    if len(vt)==z.shape[1]:
        return np.zeros(len(z),bool)
    t = np.einsum('ij,kj->ik',z,vt)
    d = z-np.einsum('ik,kj->ij',t,vt)
    return np.linalg.norm(d,axis=1)>1.e-9*np.maximum(1.,np.linalg.norm(z,axis=1))


def output_fit(z,r):
    if not (len(z)==len(r) and len(r) and np.isfinite(r).all() and (r>=0.).all()):
        raise ValueError('invalid ratio')
    u,s,vt = basis(z)
    a = np.zeros(len(s))
    penalty = 22./len(z)
    for _ in range(100):
        g = mv(u,a)
        y = r*np.exp(-g)
        grad = mv(u.T,1.-y+penalty*g)
        norm = np.max(abs(grad),initial=0.)
        if norm<=1.e-13:
            break
        hessian = np.einsum('ij,ik->jk',u,u*(y+penalty)[:,None])
        step = np.linalg.solve(hessian,grad)
        size = np.max(abs(mv(u,step)))
        a -= step/max(1.,size)
    beta = coefficients(a,s,vt)
    # Certify the issued linear representation too, not just internal coordinates.
    g = mv(z,beta)
    grad = mv(u.T,1.-r*np.exp(-g)+penalty*g)
    err = np.max(abs(grad),initial=0.)
    if not err<=1.e-9*max(1.,np.linalg.norm(r)):
        raise ArithmeticError('QLIKE score')
    return vt,beta,err


def local(q,r,center=0.,start=0.):
    """Solve a scalar box problem and return its derivative with respect to the centre."""
    a,b = -1.,1.
    d = start
    for _ in range(80):
        y = r*np.exp(-d*q)
        grad = np.sum(q*(1.-y))+22.*(d-center)
        h = 22.+np.sum(q*q*y)
        z = d-grad/h
        error = abs(d-min(1.,max(-1.,z)))
        if np.isfinite([grad,h,z]).all() and error<=2.e-15:
            return d,error,(22./h if -1.<d<1. else 0.)
        if grad>0.:
            b = d
        else:
            a = d
        d = min(1.,max(-1.,z))
        if not a<=d<=b:
            d = (a+b)/2.
    raise ArithmeticError('scalar score')


def pooled(data):
    """Profile all personal slopes, then clear the one common score."""
    if not data:
        return 0.,{}
    theta = 0.
    current = {i:0. for i in data}
    a,b = -1.,1.
    n = 1+len(data)
    for _ in range(80):
        sols = {i:local(q,r,theta,current[i]) for i,(q,r) in data.items()}
        current = {i:u[0] for i,u in sols.items()}
        gap = n*theta-sum(current.values())
        if abs(gap)<=1.e-14*n:
            return theta,sols
        if gap>0.:
            b = theta
        else:
            a = theta
        deriv = n-sum(u[2] for u in sols.values())
        theta -= gap/deriv
        if not a<theta<b:
            theta = (a+b)/2.
    raise ArithmeticError('centre score')
