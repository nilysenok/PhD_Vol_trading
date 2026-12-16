import numpy as np
from math import fsum
from itertools import permutations
def align(y,v,F,G):
 valid=y>0
 k=valid.sum(0);assert min(k)>0
 dates,d=np.unique(v[valid],return_inverse=True)
 i=np.nonzero(valid)[1]
 assert len(set(zip(d,i)))==len(i) and not np.isnat(dates).any()
 weight=np.zeros((len(dates),len(k)))
 r=weight.copy();b=weight.copy()
 weight[d,i]=1/(len(k)*k[i])
 r[d,i]=y[valid]/F[valid]
 b[d,i]=np.log(G[valid]/F[valid])
 return dates,weight,r,b
def day(weight,r,b,perm=True):
 present=weight>0
 m=present.sum(1);use=m>0
 c=weight[use];a=c*r[use];b=b[use];t=np.exp(-b)
 yes=present[use];m=m[use]
 def total(x):return np.sum(x,axis=1)
 U=total(a);V=total(a*t);W=total(c);B=total(c*b)
 S=total(a*(-np.expm1(-b))-c*b)
 J=W*np.log(U/V)-B
 N=U*total(-np.expm1(-b)*yes)/m-W*total(b*yes)/m
 A=S-N
 def center(x):return np.where(yes,x-(total(x*yes)/m)[:,None],0.)
 ca,cc,ct,cb=map(center,(a,c,t,b))
 fixed=(np.max(np.where(yes,b,-np.inf),axis=1)==np.min(np.where(yes,b,np.inf),axis=1))
 J[fixed]=0.;A[fixed]=0.;N[fixed]=S[fixed]
 out=dict(S=S,J=J,H=S-J,N=N,A=A)
 if perm:
  np.testing.assert_allclose(A,-total(ca*ct+cc*cb),atol=1.e-14,rtol=1.e-12)
  q=total(ca*ca)*total(ct*ct)+total(cc*cc)*total(cb*cb)+2*total(ca*cc)*total(ct*cb)
  assert (q>=-1.e-15).all()
  out.update(m=m,W=W,U=U,V=V,perm=np.where(fixed,0.,np.maximum(q,0)/np.maximum(m-1,1)))
 return out
def stats(x):
 s=fsum(x)
 return s,fsum(x[x>0]),fsum(x[x<0]),s-max(0.,max(x)),s-max(0.,max(np.convolve(x,np.ones(27),mode='valid'))) if len(x)>=27 else 0.
