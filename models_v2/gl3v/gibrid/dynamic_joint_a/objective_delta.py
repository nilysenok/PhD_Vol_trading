"""Termwise J(theta)-J(anchor), with stable coefficient/filter increments."""
import math
import numpy as np
from .parameters import decode
from .maths import multiply,vector,symmetric,solve_cholesky
from .adjoint_filter import forward
from .delta_parameters import increments,propagate_delta


def anchor(theta,location,prepared,tau):
    p=decode(theta,location);nll,_,_,tape=forward(p,prepared)
    for row in tape:
        ids=row['batch'].indices
        if len(ids):
            R=p.measurement[np.ix_(ids,ids)]
            row['S']=symmetric(multiply(row['H'],row['C'])+R)
            row['chol']=np.linalg.cholesky(row['S'])
            row['residual']=row['batch'].logs-p.alpha[ids]+np.diag(R)*.5-vector(row['H'],row['mean'])
    return dict(parameters=p,location=np.asarray(location,float),prepared=prepared,tau=tau,tape=tape,nll=nll)


def difference(theta,base):
    par=base['parameters'];_,delta,D=increments(par,base['location'],theta)
    dm=np.zeros(len(par.phi));dP=np.diag(D['C']);parts=[]
    for row in base['tape']:
        dm,dP=propagate_delta(par,D,row,dm,dP);ids=row['batch'].indices
        if not len(ids):continue
        H,C,K=row['H'],row['C'],row['K'];dH=D['H'][ids];dR=D['R'][np.ix_(ids,ids)]
        dC=multiply(dP,H.T)+multiply(row['P']+dP,dH.T)
        dS=symmetric(multiply(H,dC)+multiply(dH,C+dC)+dR)
        de=-D['alpha'][ids]+np.diag(dR)*.5-vector(H,dm)-vector(dH,row['mean']+dm)
        whitened=np.linalg.solve(row['chol'],dS)
        A=symmetric(np.linalg.solve(row['chol'],whitened.T).T)
        eigen=np.linalg.eigvalsh(A)
        if (eigen<=-1).any():raise ArithmeticError('842_DELTA_NONPOSITIVE_INNOVATION')
        logdet=math.fsum(math.log1p(float(v)) for v in eigen)
        chol=np.linalg.cholesky(symmetric(row['S']+dS));e1=row['residual']+de
        z1=solve_cholesky(chol,e1);z0=row['z']
        quadratic=math.fsum(float(v*w) for v,w in zip(de,z1+z0))-math.fsum(float(v*w) for v,w in zip(z0,vector(dS,z1)))
        parts.append(.5*(logdet+quadratic))
        dK=solve_cholesky(chol,(dC-multiply(K,dS)).T).T
        dm=dm+vector(K,de)+vector(dK,e1)
        dP=symmetric(dP-multiply(dK,C.T)-multiply(K+dK,dC.T))
    penalty=math.fsum(float(v*(2*r+v)) for v,r in zip(delta,par.theta))/(2*base['tau']**2)
    value=math.fsum([*parts,penalty])
    if not math.isfinite(value):raise ArithmeticError('842_DELTA_NONFINITE')
    return value
