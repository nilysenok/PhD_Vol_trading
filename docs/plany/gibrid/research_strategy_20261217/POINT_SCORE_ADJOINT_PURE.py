"""Tiny invented-array proof only; frozen process derivatives, no optimizer or IO."""
import math
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a.parameters import dimension
from models_v2.gl3v.gibrid.dynamic_joint_a.sensitivities import decode_with_derivatives
from models_v2.gl3v.gibrid.dynamic_joint_a.adjoint_filter import forward
from models_v2.gl3v.gibrid.dynamic_joint_a.gradient_data import prepare
from models_v2.gl3v.gibrid.dynamic_joint_a.maths import multiply as mul,vector as vec,symmetric as sym


def point(par,m,P,i,n):
    """Log physical point-mean plus independent decoded-parameter/state derivatives."""
    H=par.loading[i];f=par.phi**n;a=H*f;Pa=vec(P,a)
    missing=1-f*f
    eta=par.alpha[i]+np.dot(a,m)+.5*np.dot(a,Pa)+.5*np.dot(H*H*par.stationary,missing)
    seed=dict(m=a,P=.5*np.outer(a,a),
        H=f*(m+Pa)+H*par.stationary*missing,
        phi=n*par.phi**(n-1)*H*(m+Pa-H*par.stationary*f),
        C=.5*H*H*missing)
    return float(eta),seed


def forecast_seeds(par,m,P,tasks):
    ga=np.zeros(len(par.alpha));gH=np.zeros_like(par.loading)
    gp=np.zeros_like(par.phi);gC=np.zeros_like(par.stationary)
    b=np.zeros_like(m);B=np.zeros_like(P);values=[]
    for i,steps,weights,y,weight in tasks:
        if len(steps)!=len(weights) or min(steps)<1 or min(weights)<=0 or abs(sum(weights)-1)>1e-14:
            raise ValueError('FIXED_SYNTHETIC_ARRIVAL_WEIGHTS')
        parts=[point(par,m,P,i,n) for n in steps]
        mu=math.fsum(w*math.exp(e) for w,(e,_) in zip(weights,parts))
        values.append(weight*(y/mu+math.log(mu)-math.log(y)-1))
        e=weight*(1-y/mu)
        for w,(eta,s) in zip(weights,parts):
            v=e*w*math.exp(eta)/mu
            ga[i]+=v;gH[i]+=v*s['H'];gp+=v*s['phi'];gC+=v*s['C']
            b+=v*s['m'];B+=v*s['P']
    return math.fsum(values),(ga,gH,gp,gC,b,B)


def reverse_without_nll(par,tape,seeds):
    ga,gH,gphi,gC,b,B=(x.copy() for x in seeds);gR=np.zeros_like(par.measurement)
    for row in reversed(tape):
        ids=row['batch'].indices;mean,P=row['mean'],row['P']
        if len(ids):
            H,C,W,z,K=(row[k] for k in ('H','C','W','z','K'))
            v=vec(K.T,b);nubar=v  # NO direct NLL z term.
            Sbar=sym(mul(mul(K.T,B),K)-sym(np.outer(v,z)))  # NO .5*(W-zz').
            Cbar=-2*mul(B,K)+np.outer(b,z)+mul(H.T,Sbar)
            ga[ids]-=nubar
            gH[ids]+=mul(Sbar,C.T)+mul(Cbar.T,P)-np.outer(nubar,mean)
            Rbar=Sbar.copy();Rbar[np.diag_indices(len(ids))]+=.5*nubar
            gR[np.ix_(ids,ids)]+=Rbar
            b=b-vec(H.T,nubar);B=sym(B+mul(Cbar,H))
        steps=row['steps']
        if steps:
            f=par.phi**steps;missing=1-f*f;diagonal=np.diag(B)
            gf=b*row['old_mean']+2*np.einsum('ij,ij,j->i',B,row['old_P'],f,optimize=False)
            gC+=diagonal*missing
            gphi+=(gf-2*par.stationary*f*diagonal)*steps*par.phi**(steps-1)
            b=f*b;B=sym(B*f[:,None]*f[None,:])
    gC+=np.diag(B)
    return dict(alpha=ga,H=gH,R=gR,phi=gphi,stationary=gC)


def evaluate(theta,location,prepared,tasks):
    par,D=decode_with_derivatives(theta,location)
    _,m,P,tape=forward(par,prepared)  # Existing forward state; NLL value discarded.
    value,seeds=forecast_seeds(par,m,P,tasks)
    decoded=reverse_without_nll(par,tape,seeds)
    gradient=np.zeros(len(theta))
    for key in ('alpha','H','R','phi','stationary'):
        gradient+=np.einsum('ti,i->t',D[key].reshape(len(theta),-1),decoded[key].ravel(),optimize=False)
    return value,gradient


def check():
    m=2;theta=np.linspace(-.15,.2,dimension(m));location=np.array([.1,-.2])
    # Partial/missing batches, irregular civil deltas; no study data/fit.
    prepared=prepare([(0,[(0,'POSITIVE',1.2),(1,'POSITIVE',.7)]),
        (1,[(0,'MISSING',None),(1,'POSITIVE',1.6)]),
        (4,[(0,'POSITIVE',.8),(1,'INVALID',None)])],m)
    # Positive fixed mixture weights are fixture inputs, NOT a new pi estimator/HP.
    tasks=((0,(2,4,7),(.2,.3,.5),1.7,.7),(1,(1,3),(.4,.6),.9,.3))
    value,gradient=evaluate(theta,location,prepared,tasks)
    numerical=[]
    for j in range(len(theta)):
        d=np.zeros_like(theta);d[j]=1e-5
        numerical.append((evaluate(theta+d,location,prepared,tasks)[0]-
                          evaluate(theta-d,location,prepared,tasks)[0])/(2e-5))
    error=float(np.max(abs(gradient-numerical)))
    np.testing.assert_allclose(gradient,numerical,atol=2e-8,rtol=2e-6)
    # Zero upstream state/direct seeds must not introduce an NLL score.
    par,_=decode_with_derivatives(theta,location);_,_,_,tape=forward(par,prepared)
    zero=(np.zeros(m),np.zeros((m,m+1)),np.zeros(m+1),np.zeros(m+1),np.zeros(m+1),np.zeros((m+1,m+1)))
    assert all(np.count_nonzero(x)==0 for x in reverse_without_nll(par,tape,zero).values())
    print(f'PASS invented-only point-score adjoint: {len(theta)} canonical FD coords; maxabs={error:.3g}; noNLL/no fit/IO')


if __name__=='__main__':check()
