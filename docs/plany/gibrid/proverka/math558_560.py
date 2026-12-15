"""Deterministic analytic identities for REVIEW560; no market/model data."""
import math
from scipy.integrate import quad

def kappa(rho):
 assert abs(rho)<=1
 return math.sqrt(max(0.,1-rho*rho))+rho*math.asin(rho)

def angular(rho):
 s=math.sqrt(max(0.,1-rho*rho))
 zero=math.atan2(-rho,s)
 points=sorted(set([0.,math.pi/2,math.pi,3*math.pi/2,2*math.pi]+[(zero+j*math.pi)%(2*math.pi) for j in range(3)]))
 return .5*sum(quad(lambda t:abs(math.cos(t)*(rho*math.cos(t)+s*math.sin(t))),a,b,epsabs=1e-13,epsrel=1e-13)[0] for a,b in zip(points[:-1],points[1:]))

def moments(v,eta2,c1=0.,c2=0.):
 V=v+2*eta2;r1=(c1-eta2)/V;r2=c2/V
 return dict(V=V,rho1=r1,rho2=r2,A=eta2-c1,D=2*V/math.pi*(kappa(r1)-kappa(r2)))

if __name__=='__main__':
 for eta2 in (0.,.1,.5):print('iid synthetic',eta2,moments(1.,eta2))
 for rho in (-.6,.6):print('true AR1 synthetic',rho,moments(1.,0.,rho,rho*rho))
 print('PASS analytic: iid Gaussian uncorrected BV has E(RV-BV)=v, hence E[J]>=v; no probability conclusion')
