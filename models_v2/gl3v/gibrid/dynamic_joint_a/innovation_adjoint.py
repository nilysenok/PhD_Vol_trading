"""Original-coordinate gradient by innovation adjoints; no R or Q inverse."""
import math
import numpy as np
from .parameters import readonly
from .gradient_data import Prepared
from .sensitivities import decode_with_derivatives
from .maths import multiply,vector,symmetric
from .adjoint_filter import forward


def scores(par,tape):
    m=len(par.alpha);p=m+1
    ga=np.zeros(m);gH=np.zeros((m,p));gR=np.zeros((m,m));gphi=np.zeros(p);gC=np.zeros(p)
    b=np.zeros(p);B=np.zeros((p,p))
    for row in reversed(tape):
        ids=row['batch'].indices;mean,P=row['mean'],row['P']
        if len(ids):
            H,C,W,z,K=(row[k] for k in ('H','C','W','z','K'))
            v=vector(K.T,b);nubar=z+v
            Sbar=symmetric(.5*(W-np.outer(z,z))+multiply(multiply(K.T,B),K)-symmetric(np.outer(v,z)))
            Cbar=-2*multiply(B,K)+np.outer(b,z)+multiply(H.T,Sbar)
            ga[ids]-=nubar
            gH[ids]+=multiply(Sbar,C.T)+multiply(Cbar.T,P)-np.outer(nubar,mean)
            Rbar=Sbar.copy();Rbar[np.diag_indices(len(ids))]+=.5*nubar
            gR[np.ix_(ids,ids)]+=Rbar
            b=b-vector(H.T,nubar);B=symmetric(B+multiply(Cbar,H))
        steps=row['steps']
        if steps:
            f=par.phi**steps
            missing=np.array([1. if x==0 else -math.expm1(2*steps*math.log(abs(x))) for x in par.phi])
            diagonal=np.diag(B)
            gf=b*row['old_mean']+2*np.einsum('ij,ij,j->i',B,row['old_P'],f,optimize=False)
            gC+=diagonal*missing
            gphi+=(gf-2*par.stationary*f*diagonal)*steps*par.phi**(steps-1)
            b=f*b;B=symmetric(B*f[:,None]*f[None,:])
    gC+=np.diag(B)
    return ga,gH,gR,gphi,gC


def evaluate(theta,location,prepared,tau):
    if not isinstance(prepared,Prepared):raise ValueError('A_IMMUTABLE_PREPARED_BATCHES_REQUIRED')
    if not math.isfinite(tau) or tau<=0:raise ValueError('A_SYMBOLIC_TAU_POSITIVE_REQUIRED')
    par,D=decode_with_derivatives(theta,location)
    if prepared.names!=len(par.alpha):raise ValueError('A_GRADIENT_NAME_DOMAIN')
    nll,mean,P,tape=forward(par,prepared);ga,gH,gR,gphi,gC=scores(par,tape)
    ng=(np.einsum('ti,i->t',D['alpha'],ga,optimize=False)
        +np.einsum('tij,ij->t',D['H'],gH,optimize=False)
        +np.einsum('tij,ij->t',D['R'],gR,optimize=False)
        +np.einsum('ti,i->t',D['phi'],gphi,optimize=False)
        +np.einsum('ti,i->t',D['stationary'],gC,optimize=False))
    penalty=math.fsum(float(v)**2 for v in par.theta)/(2*tau*tau);gradient=ng+par.theta/(tau*tau)
    if not math.isfinite(nll+penalty) or not np.isfinite(gradient).all():raise ArithmeticError('A_NONFINITE_INNOVATION_ADJOINT')
    return dict(J=nll+penalty,nll=nll,penalty=penalty,gradient=readonly(gradient),nll_gradient=readonly(ng),
        mean=readonly(mean),covariance=readonly(P),state_kind='FINAL_FILTER_NOT_SMOOTHER',
        observation_count=prepared.observation_count,key_count=prepared.key_count,optimizer_run=False,
        backend='INNOVATION_ADJOINT_S_ONLY',R_inverse_used=False,Q_inverse_used=False,
        parameter_integration=False)
