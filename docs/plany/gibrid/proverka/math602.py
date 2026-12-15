"""Extra deterministic verification of odds contrast without any historical rows."""
from core602 import *
from decimal import Decimal as Q,localcontext
peak=0.;tested=0
with localcontext() as ctx:
 ctx.prec=80
 nu=np.array([.001,.01,.5,.5,.5,.95,.999])
 p=np.array([1.e-10,.999,.1,.5,.9,.05,1-1.e-10])
 for odds in (1e-6,.5,1.,2.,4.,1e6):
  t=solve(p,nu,odds)
  for mass,prob,prev in zip(t,p,nu):
   a,b,o=map(Q.from_float,(prob,prev,odds))
   # Quadratic root via reciprocal form, continuous through independence.
   u=1+(a+b)*(o-1)
   root=2*o*a*b/(u+(u*u-4*o*(o-1)*a*b).sqrt())
   peak=max(peak,abs(mass-float(root)));tested+=1
  assert peak<2.e-15
 print('PASS roots',tested,'max error',peak)
p=nu=np.array([.5])
t=solve(p,nu,4.)[0];f=np.array([.5+2*(.5-t),.5+2*t])
np.testing.assert_allclose(f,[5/6,7/6])
print('scenario',-np.log(f).mean(),(1/f+np.log(f)-1).mean())
