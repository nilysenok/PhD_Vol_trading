"""Past-fit filter and RTS sufficient statistics; not an issued-state smoother."""
import math
import numpy as np
from .maths import multiply,vector,symmetric,solve_cholesky,propagated


def forward(par,prepared):
    n=len(par.phi);mean=np.zeros(n);P=np.diag(par.stationary)
    predicted=[];filtered=[];parts=[];previous=prepared.batches[0].day;steps=[]
    for batch in prepared.batches:
        delta=batch.day-previous;previous=batch.day;steps.append(delta)
        mean,P=propagated(mean,P,par,delta);predicted.append((mean.copy(),P.copy()))
        ids=batch.indices
        if len(ids):
            H=par.loading[ids];R=par.measurement[np.ix_(ids,ids)]
            C=multiply(P,H.T);S=symmetric(multiply(H,C)+R);chol=np.linalg.cholesky(S)
            residual=batch.logs-par.alpha[ids]+np.diag(R)*.5-vector(H,mean)
            z=solve_cholesky(chol,residual);K=solve_cholesky(chol,C.T).T
            parts.append(.5*(len(ids)*math.log(2*math.pi)+2*math.fsum(math.log(float(v)) for v in np.diag(chol))
                +math.fsum(float(a*b) for a,b in zip(residual,z)))+batch.jacobian)
            mean=mean+vector(K,residual);T=np.eye(n)-multiply(K,H)
            P=symmetric(multiply(multiply(T,P),T.T)+multiply(multiply(K,R),K.T))
        filtered.append((mean.copy(),P.copy()))
    return math.fsum(parts),predicted,filtered,steps


def smooth(par,predicted,filtered,steps):
    """All observations lie in the same fixed PAST fit prefix."""
    means=[m.copy() for m,_ in filtered];covariances=[P.copy() for _,P in filtered]
    lag=[None]*len(means)
    for t in range(len(means)-2,-1,-1):
        pm,pP=predicted[t+1];fm,fP=filtered[t]
        f=par.phi**steps[t+1];J=solve_cholesky(np.linalg.cholesky(pP),(fP*f[None,:]).T).T
        lag[t+1]=multiply(covariances[t+1],J.T)
        means[t]=fm+vector(J,means[t+1]-pm)
        covariances[t]=symmetric(fP+multiply(multiply(J,covariances[t+1]-pP),J.T))
    return means,covariances,lag
