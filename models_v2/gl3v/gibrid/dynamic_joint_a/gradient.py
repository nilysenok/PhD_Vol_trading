"""Analytic forward MAP gradient for full chronological daily batches only."""
import math
import numpy as np
from .parameters import readonly
from .maths import multiply,vector,symmetric,solve_cholesky
from .sensitivities import decode_with_derivatives,propagate
from .gradient_data import Prepared


def right(a,b):return np.einsum('tij,jk->tik',a,b,optimize=False)


def left(a,b):return np.einsum('ij,tjk->tik',a,b,optimize=False)


def innovation(par,D,mean,P,dm,dP,batch):
    ids=batch.indices;H=par.loading[ids];dH=D['H'][:,ids,:]
    R=par.measurement[np.ix_(ids,ids)];dR=D['R'][:,ids,:][:,:,ids]
    C=multiply(P,H.T)
    dC=np.einsum('tij,kj->tik',dP,H,optimize=False)+np.einsum('ij,tkj->tik',P,dH,optimize=False)
    S=symmetric(multiply(H,C)+R)
    dS=np.einsum('tki,ij->tkj',dH,C,optimize=False)+np.einsum('ki,tij->tkj',H,dC,optimize=False)+dR
    residual=batch.logs-par.alpha[ids]+np.diag(R)*.5-vector(H,mean)
    dr=-D['alpha'][:,ids]+.5*np.diagonal(dR,axis1=1,axis2=2)-np.einsum('tki,i->tk',dH,mean,optimize=False)-np.einsum('ki,ti->tk',H,dm,optimize=False)
    chol=np.linalg.cholesky(S);W=solve_cholesky(chol,np.eye(len(ids)));z=vector(W,residual)
    quadratic=math.fsum(float(a*b) for a,b in zip(residual,z))
    nll=.5*(len(ids)*math.log(2*math.pi)+2*math.fsum(math.log(float(v)) for v in np.diag(chol))+quadratic)+batch.jacobian
    grad=.5*np.einsum('ij,tji->t',W,dS,optimize=False)-.5*np.einsum('i,tij,j->t',z,dS,z,optimize=False)+np.einsum('ti,i->t',dr,z,optimize=False)
    K=multiply(C,W)
    dK=right(dC,W)-right(left(K,dS),W)
    new_mean=mean+vector(K,residual)
    new_dm=dm+np.einsum('tik,k->ti',dK,residual,optimize=False)+np.einsum('ik,tk->ti',K,dr,optimize=False)
    T=np.eye(len(mean))-multiply(K,H)
    dT=-np.einsum('tik,kj->tij',dK,H,optimize=False)-np.einsum('ik,tkj->tij',K,dH,optimize=False)
    new_P=symmetric(multiply(multiply(T,P),T.T)+multiply(multiply(K,R),K.T))
    new_dP=(right(right(dT,P),T.T)+right(left(T,dP),T.T)
        +np.einsum('ij,tkj->tik',multiply(T,P),dT,optimize=False)
        +right(right(dK,R),K.T)+right(left(K,dR),K.T)
        +np.einsum('ij,tkj->tik',multiply(K,R),dK,optimize=False))
    return nll,grad,new_mean,new_P,new_dm,(new_dP+new_dP.transpose(0,2,1))*.5


def evaluate(theta,location,prepared,tau):
    if not isinstance(prepared,Prepared):raise ValueError('A_IMMUTABLE_PREPARED_BATCHES_REQUIRED')
    if not math.isfinite(tau) or tau<=0:raise ValueError('A_SYMBOLIC_TAU_POSITIVE_REQUIRED')
    par,D=decode_with_derivatives(theta,location);m=len(par.alpha);d=len(par.theta);p=m+1
    if prepared.names!=m:raise ValueError('A_GRADIENT_NAME_DOMAIN')
    mean=np.zeros(p);P=np.diag(par.stationary);dm=np.zeros((d,p));dP=np.zeros((d,p,p))
    for j in range(p):dP[:,j,j]=D['stationary'][:,j]
    previous=prepared.batches[0].day;parts=[];gradients=[];chol_calls=0
    for batch in prepared.batches:
        mean,P,dm,dP=propagate(par,D,mean,P,dm,dP,batch.day-previous);previous=batch.day
        if len(batch.indices):
            n,g,mean,P,dm,dP=innovation(par,D,mean,P,dm,dP,batch)
            parts.append(n);gradients.append(g);chol_calls+=1
    nll=math.fsum(parts);ng=np.array([math.fsum(float(g[j]) for g in gradients) for j in range(d)])
    penalty=math.fsum(float(v)**2 for v in par.theta)/(2*tau*tau);gradient=ng+par.theta/(tau*tau)
    if not math.isfinite(nll+penalty) or not all(np.isfinite(v).all() for v in (gradient,mean,P,dm,dP)):
        raise ArithmeticError('A_NONFINITE_ANALYTIC_GRADIENT')
    return dict(J=nll+penalty,nll=nll,penalty=penalty,gradient=readonly(gradient),nll_gradient=readonly(ng),
        mean=readonly(mean),covariance=readonly(P),mean_gradient=readonly(dm),covariance_gradient=readonly(dP),
        chol_calls=chol_calls,observation_count=prepared.observation_count,key_count=prepared.key_count,
        optimizer_run=False,finite_differences_in_production=False,parameter_integration=False)
