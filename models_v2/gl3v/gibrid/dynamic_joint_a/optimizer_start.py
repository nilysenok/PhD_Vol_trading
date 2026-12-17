"""One fixed past spectral initialization; not a search over seeds or regimes."""
import math
import numpy as np
from .parameters import readonly
from .maths import multiply


def location(prepared):
    logs=[[] for _ in range(prepared.names)]
    for batch in prepared.batches:
        for i,value in zip(batch.indices,batch.logs):logs[int(i)].append(float(value))
    if any(not x for x in logs):raise ValueError('A_NO_POSITIVE_LOCATION')
    return readonly([math.fsum(x)/len(x) for x in logs])


def spectral(matrix):
    """Stored-float exact eigenvalue ties: larger rho, first basis projection."""
    M=np.asarray(matrix,float)
    if M.ndim!=2 or M.shape[0]!=M.shape[1] or not np.array_equal(M,M.T):raise ValueError('A_SYMMETRIC_START_MATRIX')
    if not np.isfinite(M).all():raise ValueError('A_FINITE_START_MATRIX')
    if not np.any(M):return 0.,np.zeros(len(M))
    values,vectors=np.linalg.eigh(M)
    rho=float(max(values,key=lambda v:(abs(v),v)));basis=vectors[:,values==rho]
    for i in range(len(M)):
        candidate=np.einsum('ij,j->i',basis,basis[i],optimize=False)
        norm=math.sqrt(math.fsum(float(v*v) for v in candidate))
        if norm:
            candidate/=norm;first=np.flatnonzero(candidate)[0]
            if candidate[first]<0:candidate=-candidate
            return rho,candidate
    raise ArithmeticError('A_EMPTY_COMPUTED_EIGENSPACE')


def full_start(diagonal,prepared,reference,domain_start,cut):
    """Zero rows describe initialization only, never RV/likelihood imputation."""
    m=prepared.names;axis=np.zeros((cut-domain_start,m))
    for batch in prepared.batches:axis[batch.day-domain_start,batch.indices]=batch.logs-reference[batch.indices]
    theta=np.asarray(diagonal,float).copy();theta[m:2*m]=0.;theta[2*m]=0.
    if len(axis)<2:return readonly(theta),dict(rho=0.,rank_zero=True)
    C0=multiply(axis.T,axis)/len(axis);C1=multiply(axis[1:].T,axis[:-1])/(len(axis)-1)
    M=(C1+C1.T)*.5;M[np.diag_indices(m)]=0.
    rho,b=spectral(M);theta[m:2*m]=math.sqrt(abs(rho))*b;theta[2*m]=rho/(1+float(np.trace(C0)))
    return readonly(theta),dict(rho=rho,rank_zero=(rho==0.),civil_days=len(axis),
        C0=readonly(C0),C1=readonly(C1),M=readonly(M),direction=readonly(b),
        numerical_tie_policy='EXACT_STORED_EIGENVALUES_THEN_CANONICAL_PROJECTION')
