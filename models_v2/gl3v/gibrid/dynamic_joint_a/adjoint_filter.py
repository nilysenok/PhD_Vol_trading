"""Joseph forward tape for an innovation adjoint; only S is factorized."""
import math
import numpy as np
from .maths import multiply,vector,symmetric,solve_cholesky,propagated


def forward(par,prepared):
    n=len(par.phi);mean=np.zeros(n);P=np.diag(par.stationary)
    previous=prepared.batches[0].day;parts=[];tape=[]
    for batch in prepared.batches:
        delta=batch.day-previous;previous=batch.day;old_mean,old_P=mean,P
        mean,P=propagated(mean,P,par,delta)
        row=dict(batch=batch,steps=delta,old_mean=old_mean,old_P=old_P,mean=mean,P=P)
        ids=batch.indices
        if len(ids):
            H=par.loading[ids];R=par.measurement[np.ix_(ids,ids)]
            C=multiply(P,H.T);S=symmetric(multiply(H,C)+R);chol=np.linalg.cholesky(S)
            residual=batch.logs-par.alpha[ids]+np.diag(R)*.5-vector(H,mean)
            W=solve_cholesky(chol,np.eye(len(ids)));z=vector(W,residual);K=multiply(C,W)
            parts.append(.5*(len(ids)*math.log(2*math.pi)+2*math.fsum(math.log(float(v)) for v in np.diag(chol))
                +math.fsum(float(a*b) for a,b in zip(residual,z)))+batch.jacobian)
            row.update(H=H,C=C,W=W,z=z,K=K)
            mean=mean+vector(K,residual);T=np.eye(n)-multiply(K,H)
            P=symmetric(multiply(multiply(T,P),T.T)+multiply(multiply(K,R),K.T))
        tape.append(row)
    return math.fsum(parts),mean,P,tape
