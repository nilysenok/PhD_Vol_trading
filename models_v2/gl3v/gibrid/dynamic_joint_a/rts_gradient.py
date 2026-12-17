"""Exact Fisher-identity MAP gradient, smoothing only the closed fit prefix."""
import math
import numpy as np
from .parameters import readonly
from .sensitivities import decode_with_derivatives
from .gradient_data import Prepared
from .maths import multiply,vector,solve_cholesky
from .rts_filter import forward,smooth


def structural_scores(par,prepared,means,covariances,lag,steps):
    m=len(par.alpha);p=m+1
    ga=np.zeros(m);gH=np.zeros((m,p));gR=np.zeros((m,m));gphi=np.zeros(p);gC=np.zeros(p)
    gC+=.5*(1/par.stationary-(means[0]**2+np.diag(covariances[0]))/par.stationary**2)
    inverse={}
    for t,batch in enumerate(prepared.batches):
        mean,P=means[t],covariances[t];ids=batch.indices
        if len(ids):
            key=tuple(ids)
            if key not in inverse:
                R=par.measurement[np.ix_(ids,ids)]
                inverse[key]=solve_cholesky(np.linalg.cholesky(R),np.eye(len(ids)))
            W=inverse[key];H=par.loading[ids];R=par.measurement[np.ix_(ids,ids)]
            e=batch.logs-par.alpha[ids]+np.diag(R)*.5-vector(H,mean);z=vector(W,e)
            ga[ids]-=z
            gH[ids]-=multiply(W,np.outer(e,mean)-multiply(H,P))
            E=np.outer(e,e)+multiply(multiply(H,P),H.T)
            score=.5*(W-multiply(multiply(W,E),W))
            score[np.diag_indices(len(ids))]+=.5*z
            gR[np.ix_(ids,ids)]+=score
        if t:
            delta=steps[t];f=par.phi**delta
            missing=np.array([1. if v==0 else -math.expm1(2*delta*math.log(abs(v))) for v in par.phi])
            variance=par.stationary*missing
            previous=means[t-1];Eprev=previous**2+np.diag(covariances[t-1])
            Ecross=mean*previous+np.diag(lag[t]);Enow=mean**2+np.diag(P)
            Eres=Enow-2*f*Ecross+f*f*Eprev
            gv=.5*(1/variance-Eres/(variance*variance))
            gf=-(Ecross-f*Eprev)/variance
            gC+=gv*missing;gphi+=(gf-2*par.stationary*f*gv)*delta*par.phi**(delta-1)
    return ga,gH,gR,gphi,gC


def evaluate(theta,location,prepared,tau):
    if not isinstance(prepared,Prepared):raise ValueError('A_IMMUTABLE_PREPARED_BATCHES_REQUIRED')
    if not math.isfinite(tau) or tau<=0:raise ValueError('A_SYMBOLIC_TAU_POSITIVE_REQUIRED')
    par,D=decode_with_derivatives(theta,location)
    if prepared.names!=len(par.alpha):raise ValueError('A_GRADIENT_NAME_DOMAIN')
    nll,predicted,filtered,steps=forward(par,prepared)
    if prepared.observation_count:
        means,covariances,lag=smooth(par,predicted,filtered,steps)
        ga,gH,gR,gphi,gC=structural_scores(par,prepared,means,covariances,lag,steps)
        ng=(np.einsum('ti,i->t',D['alpha'],ga,optimize=False)
            +np.einsum('tij,ij->t',D['H'],gH,optimize=False)
            +np.einsum('tij,ij->t',D['R'],gR,optimize=False)
            +np.einsum('ti,i->t',D['phi'],gphi,optimize=False)
            +np.einsum('ti,i->t',D['stationary'],gC,optimize=False))
    else:ng=np.zeros(len(par.theta))
    penalty=math.fsum(float(v)**2 for v in par.theta)/(2*tau*tau);gradient=ng+par.theta/(tau*tau)
    if not math.isfinite(nll+penalty) or not np.isfinite(gradient).all():raise ArithmeticError('A_NONFINITE_FISHER_GRADIENT')
    return dict(J=nll+penalty,nll=nll,penalty=penalty,gradient=readonly(gradient),nll_gradient=readonly(ng),
        mean=readonly(filtered[-1][0]),covariance=readonly(filtered[-1][1]),state_kind='FINAL_FILTER_NOT_SMOOTHER',
        observation_count=prepared.observation_count,key_count=prepared.key_count,optimizer_run=False,
        smoother_scope='PAST_FIT_LIKELIHOOD_ONLY',parameter_integration=False)
