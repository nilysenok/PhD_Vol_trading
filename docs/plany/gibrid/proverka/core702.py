from core701 import *
from core696 import panel
def target(days,axis,end):
 raw=labels(days,axis,end)
 ok=~np.isnat(raw).any((1,2))
 v=raw[ok]
 assert len(v)>=2 and (v==v[:,:1,:]).all()
 assert (v>days[ok,None,None]).all() and (v<end).all()
 return ok,v
def normalize(R):
 assert np.all(R[IJ]>0) and (R.diagonal()==0).all()
 mult=np.ones(17)
 for j in range(500):
  W=R*np.outer(mult,mult)
  deg=W.sum(1)
  if abs(deg-1).max()<2.e-14:break
  mult/=np.sqrt(deg)
 else:raise ArithmeticError('normalization')
 assert np.max(abs(W.sum(1)-1))<=1.e-11
 v=np.log((W+EYE)/(R+EYE))
 assert abs(v[IJ]-np.add.outer(np.log(mult),np.log(mult))[IJ]).max()<1.e-10
 assert np.ptp([v[a4,b4]+v[c4,d4],v[a4,c4]+v[b4,d4],v[a4,d4]+v[b4,c4]],axis=0).max()<1.e-10
 eq(W,W.T)
 return W
def mnorm(x,M):
 return np.sqrt(np.einsum('...i,ij,...j->...',x,M,x))
def orbit(g,H0,Z):
 b=g.sum()/(22+H0.sum())
 M=22*EYE+np.einsum('ij,jk,kl->il',P0,H0,P0)
 q=mul(P0,g-b*H0.sum(1))
 rhs=mul(BASIS.T,q)
 rows=[];spec=np.linalg.eigvalsh(lap(Z))
 for j in range(-1,17):
  w=E if j<0 else np.roll(Z,(j,j),axis=(0,1))
  L=lap(w)
  if j>=0:assert abs(np.linalg.eigvalsh(L)-spec).max()<=1.e-10
  N=M+22*L
  small=np.einsum('ij,ik,kl->jl',BASIS,N,BASIS)
  d=mul(BASIS,solve(small,rhs,assume_a='pos'))
  assert abs(mul(N,d)-q).max()/(1+abs(g).max())<=1.e-10
  assert abs(d.sum())<1.e-10
  if j<0:e=d
  else:
   eq(mul(N,d-e),22*mul(lap(E)-L,e))
   rows.append(d)
 vals=np.stack(rows)
 ne=mnorm(e,M);nd=mnorm(vals,M)
 assert ne>1.e-12 and nd.min()>1.e-12
 B=vals*(ne/nd[:,None]);eq(mnorm(B,M),np.full(17,ne))
 weights=np.einsum('ji,ik,k->j',vals,M,e)/ne**2
 A=vals-np.outer(weights,e)
 eq(mul(A,mul(M,e)),np.zeros(17))
 U=dict(S=vals-e,V=B-e,A=A)
 for k,x in U.items():
  eq(x.sum(1),np.zeros(17))
  assert np.isfinite(x).all()
 return b,e,vals,U,M
def tangents(X,U):
 raw=X[:,None,:]*U
 return raw-raw.mean(2,keepdims=True)
def barrier(x):
 maximum=abs(x[:,0]).max()
 difference=abs(x[:,0]-x[:,1:].mean(1)).max()
 assert min(maximum,difference)>1.e-12
 return dict(maximum=maximum,difference=difference)
def evaluate(ell,r,N):
 day=np.einsum('ti,tki->tk',r-1,ell)/17
 W=day.mean(0)
 hess=np.einsum('ti,tki,tki->k',r,ell,ell)/r.size
 assert np.isfinite(W).all() and np.isfinite(hess).all()
 score=[dict(k=j,W=W[j],H=hess[j],norm=N[j]) for j in range(17)]
 delta=day[:,0]-day[:,1:].mean(1)
 minimum=(delta.sum()-delta.max())/(len(day)-1)
 return score,dict(own=W[0],other=W[1:].mean(),minimum=minimum,wins=int(sum(W[0]-W[1:]>1.e-10)),good=int(W[0]>1.e-10 and minimum>1.e-10))
