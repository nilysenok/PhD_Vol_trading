"""Invented Gaussian-law LATE information check; no readers, fits or forecasts saved."""
import math
import numpy as np
from numpy.polynomial.hermite_e import hermegauss


def propagate(m,P,phi,V,n):
    f=phi**n
    return f*m,P*f[:,None]*f[None,:]+np.diag(V*(1-f*f))


def logmean(m,P,phi,V,H,alpha,n):
    a,B=propagate(m,P,phi,V,n)
    return alpha+np.einsum('i,i->',H,a)+.5*np.einsum('i,ij,j->',H,B,H,optimize=False)


def check():
    nodes,weights=hermegauss(61);weights=weights/math.sqrt(2*math.pi)
    count=0
    for pg,pi in ((.85,.4),(-.9,.4),(.7,-.8),(0.,0.)):
        phi=np.array([pg,pi]);V=np.array([1.,.6]);H=np.array([.7,1.]);alpha=.1
        m9=np.array([.2,-.1]);P9=np.array([[.8,.1],[.1,.4]])
        m0,P0=propagate(m9,P9,phi,V,1)
        C=np.einsum('ij,j->i',P0,H,optimize=False)
        S=float(np.einsum('i,i->',H,C)+.3)
        reduction=np.outer(C,C)/S;P1=P0-reduction
        means=[];v=[];coeff=[]
        for n in (1,5,22):
            pre=logmean(m0,P0,phi,V,H,alpha,n)
            held=logmean(m9,P9,phi,V,H,alpha,n+1)
            assert abs(pre-held)<1e-14  # Same target; no origin/h relabel.
            g=H*phi**n;c=float(np.einsum('i,i->',g,C))/math.sqrt(S)
            vn=float(np.einsum('i,ij,j->',g,reduction,g,optimize=False))
            assert abs(c*c-vn)<1e-14
            exact=.5*vn
            measured=math.fsum(float(w)*(-c*float(z)+.5*vn) for z,w in zip(nodes,weights))
            assert abs(exact-measured)<1e-13
            rho=max(abs(phi));bound=(float(np.einsum('i,i->',H,H))*np.linalg.norm(reduction,2)*rho**(2*n))
            assert vn<=bound+1e-14
            means.append(math.exp(pre));v.append(vn);coeff.append(c);count+=1
        omega=np.array([.2,.3,.5]);p=omega*np.array(means);p=p/p.sum()
        logs=np.log(p)[None,:]+nodes[:,None]*np.array(coeff)[None,:]-.5*np.array(v)[None,:]
        ratio_log=np.logaddexp.reduce(logs,axis=1)
        gain=math.fsum(-float(w)*float(z) for w,z in zip(weights,ratio_log))
        upper=.5*float(np.einsum('i,i->',p,np.array(v)))
        assert -1e-13<=gain<=upper+1e-13<=.5*max(v)+2e-13
        meanratio=math.fsum(float(w)*math.exp(float(z)) for w,z in zip(weights,ratio_log))
        assert abs(meanratio-1)<1e-13
    print(f'PASS invented-only LATE: {count} fixed-day identities, 4 independent-clock mixtures/Jensen bounds, same-target semigroup; no IO/fit')


if __name__=='__main__':check()
