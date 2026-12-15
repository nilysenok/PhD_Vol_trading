from audit694 import *
from decimal import Decimal as Z,getcontext
getcontext().prec=60
for key,row,sig,axes,v,ok,F,W in archive():
 if key['block']!='2017Q1':continue
 r=outcomes(axes,v[ok],F[ok])[:,:,2]
 m=partition(r,'V').mean(2)
 x=aggregate(W[ok,:,2,:])
 terms=[(list(map(Z,d)),Z(u),Z(z)) for d,u,z in zip(x,m[0],m[1])]
 def norm(beta):
  grad=[Z(0)]+[22*q for q in beta[1:]]
  for d,l,h in terms:
   neg=-sum(t*j for t,j in zip(d,beta))
   dif=(l+h)/(1+neg.exp())-h
   for i,z in enumerate(d):grad[i]+=z*dif
  return max(map(abs,grad))
 start=[(sum(h for d,l,h in terms)/sum(l for d,l,h in terms)).ln()]+[Z(0)]*3
 den=1+norm(start)
 for name in [D/'gate694.csv',P/'early_694/gate.csv']:
  z=load(name).query("block=='2017Q1' and h==22 and channel=='V' and mode=='R'").iloc[0]
  r=norm([Z(z[k]) for k in ('g0','g1','g2','g3')])/den
  print(name,r)
  assert r<=Z('1e-10')
 print('PASS')
 break
