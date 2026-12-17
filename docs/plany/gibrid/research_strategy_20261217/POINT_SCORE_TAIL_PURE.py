"""Invented-only derivative-tail bound proof; no source, fitting or optimizer."""
import math
import numpy as np
from .POINT_SCORE_ADJOINT_PURE import point
from models_v2.gl3v.gibrid.dynamic_joint_a.parameters import dimension
from models_v2.gl3v.gibrid.dynamic_joint_a.sensitivities import decode_with_derivatives
from models_v2.gl3v.gibrid.dynamic_joint_a.gradient import evaluate
from models_v2.gl3v.gibrid.dynamic_joint_a.gradient_data import prepare
from models_v2.gl3v.gibrid.dynamic_joint_a.tail import log_mean_sup


def bounds(par,m,P,dm,dP,i):
    n=len(par.alpha);j=i+1;lam=float(par.loading[i,0]);V=par.stationary
    direct=np.zeros(len(par.theta))
    direct[i]=1.
    direct[n+i]=abs(m[0])+abs(lam)*(abs(P[0,0])+V[0])+abs(P[0,j])
    direct[2*n]=abs(lam*m[0])+.5*lam*lam*(abs(P[0,0])+V[0])+abs(lam*P[0,j])
    direct[2*n+j]=abs(m[j])+.5*(abs(P[j,j])+V[j])+abs(lam*P[0,j])+abs(par.phi[j])*V[j]
    direct[3*n+1+i]=.5*V[j]
    chain=(abs(lam)*abs(dm[:,0])+abs(dm[:,j])+.5*lam*lam*abs(dP[:,0,0])+
           abs(lam)*abs(dP[:,0,j])+.5*abs(dP[:,j,j]))
    return direct,direct+chain


def value_gradient(par,D,m,P,dm,dP,i,n):
    eta,s=point(par,m,P,i,n)
    grad=(D['alpha'][:,i]+np.einsum('ti,i->t',D['H'][:,i],s['H'],optimize=False)+
          np.einsum('ti,i->t',D['phi'],s['phi'],optimize=False)+
          np.einsum('ti,i->t',D['stationary'],s['C'],optimize=False)+
          np.einsum('ti,i->t',dm,s['m'],optimize=False)+
          np.einsum('tij,ij->t',dP,s['P'],optimize=False))
    return math.exp(eta),grad


def check():
    checked=0
    for n in (1,2,3,10,100,10000,1000000,1000000000):
        xstar=0. if n==1 else math.sqrt((n-1)/(n+1))
        for x in (0.,.1,.9,.999999,np.nextafter(1.,0.),xstar):
            value=n*(1-x*x)*(x**(n-1))
            assert value<=1+2e-15
            checked+=1
    names=2;theta=np.linspace(-.15,.2,dimension(names));location=np.array([.1,-.2])
    data=prepare([(0,[(0,'POSITIVE',1.2),(1,'POSITIVE',.7)]),
                  (2,[(0,'MISSING',None),(1,'POSITIVE',1.6)]),
                  (5,[(0,'POSITIVE',.8),(1,'INVALID',None)])],names)
    cases=[]
    for phi in (.8,.999999,np.nextafter(1.,0.)):
        t=theta.copy();t[2*names]=np.arctanh(phi);t[2*names+1]=np.arctanh(-phi)
        t[3*names+1]=math.log(.7*(1-phi*phi));cases.append(t)
    for t in cases:
        par,D=decode_with_derivatives(t,location)
        result=evaluate(t,location,data,1.)  # No solver: only existing forward sensitivities.
        m,P,dm,dP=(result[k] for k in ('mean','covariance','mean_gradient','covariance_gradient'))
        i=0;direct,B=bounds(par,m,P,dm,dP,i)
        M=math.exp(float(log_mean_sup(par,m,P)[i]));terms=[]
        for n in range(1,201):
            mu,grad=value_gradient(par,D,m,P,dm,dP,i,n)
            assert mu<=M*(1+1e-12)
            assert (abs(grad)<=B+1e-10).all()
            w=.3*.7**(n-1);terms.append((w*mu,w*mu*grad))
        F=math.fsum(v for v,g in terms)
        g=np.array([math.fsum(float(a[k]) for v,a in terms) for k in range(len(t))])
        for cutoff in (5,10,20):
            A=math.fsum(v for v,a in terms[:cutoff])
            ga=np.array([math.fsum(float(a[k]) for v,a in terms[:cutoff]) for k in range(len(t))])
            eps=M*.7**cutoff;epsg=B*eps
            assert F-A<=eps*(1+1e-12)
            assert (abs(g-ga)<=epsg+1e-11).all()
            y=1.3
            score=g*(1/F-y/(F*F));partial=ga*(1/A-y/(A*A))
            scorebound=(1/A+y/A**2)*epsg+abs(ga)*(1/A**2+2*y/A**3)*eps
            assert (abs(score-partial)<=scorebound+1e-10).all()
    print(f'PASS invented-only tail: {checked} power cases, 3 extreme-phi filters, 12 full-chain bounds, 9 score-tail checks; no fits/IO')


if __name__=='__main__':check()
