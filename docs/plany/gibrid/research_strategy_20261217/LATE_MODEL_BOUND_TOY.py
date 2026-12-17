"""Synthetic only: all-name optimistic reduction and trace-envelope inequality."""
import numpy as np
from . import LATE_MODEL_BOUND as b
from . import LATE_MODEL_BOUND_RUN as runner
from models_v2.gl3v.gibrid.dynamic_joint_a.parameters import decode,dimension,null_embedding


def check():
    try:runner.run('x','y')
    except PermissionError:pass
    else:raise AssertionError('default read opened')
    n=17;t=np.zeros(dimension(n));t[n:2*n]=np.linspace(.2,.8,n)
    t[2*n:3*n+1]=np.arctanh(np.linspace(.4,.8,n+1))
    for theta in (t,null_embedding(t,n)):
        p=decode(theta,np.zeros(n));u=np.arange(18)/18
        P9=.7*np.diag(p.stationary)+.02*np.outer(u,u)
        upper,D=b.envelope(p,P9)
        pre=P9*p.phi[:,None]*p.phi[None,:]+np.diag(p.innovation)
        H=p.loading[:3];C=np.einsum('ij,kj->ik',pre,H,optimize=False)
        S=np.einsum('ki,ij->kj',H,C,optimize=False)+p.measurement[:3,:3]
        v=np.linalg.solve(np.linalg.cholesky(S),C.T)
        partial=np.einsum('ki,kj->ij',v,v,optimize=False)
        assert np.linalg.eigvalsh(D-partial).min()>-1e-12
        for i in range(17):
            for hi,h in enumerate((1,5,22)):
                for distance in (h,h+5,h+100):
                    g=p.loading[i]*p.phi**distance
                    actual=.5*np.einsum('i,ij,j->',g,D,g,optimize=False)
                    subset=.5*np.einsum('i,ij,j->',g,partial,g,optimize=False)
                    assert subset<=actual+1e-12<=upper[i,hi]+2e-12
        assert np.isfinite(upper).all() and (upper>=0).all()
    print('PASS synthetic only: D/J, ALL17 dominates subset, 306 point-envelope checks, one current propagation/default deny; no actual reads')


if __name__=='__main__':check()
