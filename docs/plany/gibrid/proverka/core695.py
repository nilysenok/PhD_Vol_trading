from core693 import *
import core693 as prior
from scipy.linalg import helmert
OLD={'U':'VL','K':'VR','J':'U'}
CENT=np.eye(17)-1/17
BASIS=helmert(17).T
def inv_center(H,basis=BASIS):
 d=np.einsum('tij,jk->tik',H,basis)
 h=np.einsum('ij,tik->tjk',basis,d)
 u=np.linalg.solve(h,np.broadcast_to(basis.T,(len(H),16,17)))
 q0=np.einsum('ij,tjk->tik',basis,u)
 eq(q0,q0.transpose(0,2,1))
 eq(q0.sum(2),np.zeros((len(H),17)))
 eq(np.einsum('tnm,tmj->tnj',q0,d),np.broadcast_to(basis,d.shape))
 return q0
def operators(C,basis=BASIS):
 v=np.eye(17)*C
 trace=np.einsum('ij,tij->t',CENT,C)
 q=16/trace
 Qs=q[:,None,None]*CENT
 eq(inv_center(np.eye(17)/q[:,None,None],basis),Qs)
 Q=[Qs]
 for H in [v,C]:
  u=inv_center(H,basis)
  Q.append(u*(16*q/np.trace(u,axis1=1,axis2=2))[:,None,None])
 for y in Q:
  eq(np.trace(y,axis1=1,axis2=2),16*q)
  eq(y,y.swapaxes(1,2))
  eq(y.sum(2),np.zeros_like(y[:,:,0]))
 return q,Q
def clock(t,v):
 assert len(v)==len(t) and not np.isnat(v).any()
 assert np.all(t[:-1]<t[1:]) and np.all(v[1:]>v[:-1]) and (v>t[:,None,None]).all()
 mature=v.max((1,2))
 end=np.searchsorted(mature,t,side='left')
 return mature,end,np.maximum(end-22,0)
def signals(t,v,r):
 n=len(t)
 mature,end,start=clock(t,v)
 links=[];history=[]
 for z,h in enumerate(H):
  a=r[:,:,z].mean(1)
  e=r[:,:,z]-a[:,None]
  M=np.empty(n);C=np.empty((n,17,17))
  for j,(b,f) in enumerate(zip(start,end)):
   k=f-b
   assert not k or (mature[b:f]<t[j]).all()
   assert f==n or mature[f]>=t[j]
   M[j]=(22+a[b:f].sum())/(22+k)
   C[j]=(22*np.eye(17)+np.einsum('ti,tj->ij',e[b:f],e[b:f]))/(22+k)
  q,Q=operators(C)
  vs=abs(Q[1]-Q[0]).max((1,2));av=abs(Q[2]-Q[1]).max((1,2))
  for j,(b,f) in enumerate(zip(start,end)):
   history.append(dict(t=str(t[j]),h=h,k=f-b,first=str(t[b]) if f>b else '',last=str(t[f-1]) if f>b else '',mature=str(mature[f-1]) if f>b else '',M=M[j],q=q[j],VS=vs[j],AV=av[j]))
  links.append((M,Q,e))
 return links,sorted(history,key=lambda d:(d['t'],d['h']))
def estimate(code,x,M,Q,e):
 i='SVA'.index(code[0])
 if code.endswith('E'):i-=1
 y=Q[i] if i>=0 else np.broadcast_to(CENT,(len(e),17,17))
 w=x.copy()
 if code.endswith('C'):w[:,:,1:]=0.
 scale=np.ones_like(M) if code.endswith('L') else M
 u=scale[:,None,None]*w
 g=np.einsum('tnj,tn->nj',u,np.einsum('tnm,tm->tn',y,e))/17
 tmp=np.einsum('tnm,tmj->tnmj',y,u)
 A=np.empty((17,4,68))
 for i in range(17):A[i]=dgemm(1/17,u[:,i],tmp[:,i].reshape(len(e),68),trans_a=True)
 if code.endswith('G'):
  rhs=g.sum(0)
  matrix=A.reshape(17,4,17,4).sum((0,2))+22*np.eye(4)
 else:
  rhs=g.ravel()
  matrix=A.reshape(68,68)+22*np.kron(np.eye(17)-(0 if code.endswith('D') else 1/18),np.eye(4))
 eq(matrix,matrix.T)
 z=solve(matrix,rhs,assume_a='pos')
 residual=abs(np.einsum('ij,j->i',matrix,z)-rhs).max()/(1+abs(rhs).max())
 assert np.isfinite(z).all() and residual<=1.e-10
 b=np.broadcast_to(z.reshape(-1,4),(17,4))
 theta=z if code.endswith('G') else np.zeros(4) if code.endswith('D') else b.sum(0)/18
 return b,theta,residual
def fit_new(r,w,t,v):
 if not len(r):return {k:(np.zeros((17,3,4)),np.zeros((3,4)),0.) for k in CODES},[]
 links,history=signals(t,v,r)
 assert len(t)>=22 and any(d['k']>0 for d in history)
 sol={}
 for code in CODES:
  u=[]
  for j in range(3):
   x=w[:,:,j]
   u.append(solve_one(OLD[code],x,r[:,:,j]) if code in OLD else estimate(code,x,*links[j]))
  sol[code]=np.stack([b for b,t,e in u],1),np.stack([t for b,t,e in u]),max(e for b,t,e in u)
 for x,y in [('VE','SR'),('AE','VR')]:
  for a,b in zip(sol[x],sol[y]):np.testing.assert_equal(a,b)
 return sol,history
