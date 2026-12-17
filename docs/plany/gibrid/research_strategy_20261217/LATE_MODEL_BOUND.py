"""Pure MODEL_ONLY optimistic ALL17-current-information envelope; no forecasts/Y."""
import numpy as np


def current_reduction(parameters,P9):
    p=parameters;P=np.asarray(P9,float)
    if P.shape!=(18,18) or not np.isfinite(P).all():raise ValueError('MODEL_BOUND_STATE_SHAPE')
    if not np.array_equal(P,P.T) or np.linalg.eigvalsh(P).min()<0:
        raise ValueError('MODEL_BOUND_STATE_PSD')
    pre=P*p.phi[:,None]*p.phi[None,:]+np.diag(p.innovation)
    H=p.loading;C=np.einsum('ij,kj->ik',pre,H,optimize=False)
    S=np.einsum('ki,ij->kj',H,C,optimize=False)+p.measurement;S=(S+S.T)*.5
    L=np.linalg.cholesky(S);V=np.linalg.solve(L,C.T)
    reduction=np.einsum('ki,kj->ij',V,V,optimize=False)
    return reduction


def envelope(parameters,P9):
    D=current_reduction(parameters,P9);out=np.empty((17,3))
    for i,lam in enumerate(parameters.loading[:,0]):
        rho=max(abs(parameters.phi[0]),abs(parameters.phi[i+1]))
        trace=float(D[0,0]+D[i+1,i+1])
        if trace<0 or not np.isfinite(trace):raise ValueError('MODEL_BOUND_REDUCTION_TRACE')
        for hi,h in enumerate((1,5,22)):
            out[i,hi]=.5*(float(lam)**2+1)*trace*rho**(2*h)
    if not np.isfinite(out).all() or (out<0).any():raise ValueError('MODEL_BOUND_FINITE')
    return out,D
