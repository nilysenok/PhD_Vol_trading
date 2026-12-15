"""K691. Block normal equations using cross-moments."""
from core687 import *
from scipy.linalg.blas import dgemm
from scipy.linalg import solve
RULES=['B','XP','T','P','OR']+[a+b for a in 'SVA' for b in 'RLEGD']+list('UCKJ')
CODES=RULES[5:]
B=np.tile(np.eye(12),(17,1))
REG=22*(np.eye(204)-np.kron(np.ones((17,17)),np.eye(12))/18)
def project(x):return x.reshape(17,12).sum(0)
def networks():
 q=np.eye(51)-graphs()
 return dict(zip('SVAKJ',[*q,(q[0]+q[1])*.5]))
def pure(x,w):
 mat=np.zeros((51,4,51,4))
 j=np.arange(51)
 mat[j,:,j,:]=np.einsum('tni,tnj->nij',x[:,:,None]*w,w)
 return mat.reshape(204,204)
def dot(x,w):return np.einsum('tn,tni->ni',x,w).reshape(204)
def systems(r,w):
 n=len(r)
 r=r.reshape(n,51)
 w=w.reshape(n,51,4)
 assert np.isfinite(r).all() and (r>=0).all() and np.isfinite(w).all()
 u=pure((1+r)/68,w)
 q=dot((r-1)/34,w)
 yield 'U',u,q
 yield 'C',pure(r/17,w),2*q
 if n:
  Q=dgemm(alpha=1/68,a=(r[:,:,None]*w).reshape(n,204),b=w.reshape(n,204),trans_a=True)
  W=dgemm(alpha=1/34,a=w.reshape(n,204),b=w.reshape(n,204),trans_a=True)
 else:Q=W=np.zeros((204,204))
 for name,P in networks().items():
  nbr=np.einsum('ij,tj->ti',P,r)
  rhs=q+dot((r-nbr)/34,w)
  edge=np.kron(P,np.ones((4,4)))
  g=u+pure((r+nbr)/68,w)-(Q+Q.T)*edge
  if name in 'SVA':
   yield name+'R',g,rhs
   yield name+'L',u+pure(np.ones_like(r)/34,w)-W*edge,rhs
   yield name+'E',g,q
   yield name+'G',g,rhs
   yield name+'D',g,rhs
  else:yield name,g,rhs
def normal(code,A,d):
 if code.endswith('G'):
  rhs=project(d)
  M=A.reshape(17,12,17,12).sum((0,2))+22*np.eye(12)
 else:
  M=A+(np.eye(204)*22 if code.endswith('D') else REG)
  rhs=d
 eq(M,M.T)
 v=solve(M,rhs,assume_a='pos')
 err=abs(np.einsum('ij,j->i',M,v)-rhs).max()
 assert np.isfinite(v).all() and err<=1.e-9*(1+abs(rhs).max())
 if code.endswith('G'):b=np.tile(v,17);t=v
 else:
  b=v;t=np.zeros(12) if code.endswith('D') else project(v)/18.
 return b.reshape(17,3,4),t.reshape(3,4),err
def fit(r,w):
 sol={k:normal(k,A,d) for k,A,d in systems(r,w)}
 assert set(sol)==set(CODES)
 return sol
def distinguish(sol):
 return {(k+'R',code):abs(sol[k+'R'][0]-sol[code][0]).max() for k in 'SVA' for code in [k+q for q in 'LEGD']+list('UCKJ')}
def issue(xp,t,beta):
 w=inputs(xp,t)
 b=np.einsum('tnhj,knhj->tnhk',w,beta)
 cap=np.log(2.)
 marks=abs(b)>cap
 f=xp[:,:,:,None]*np.exp(np.clip(b,-cap,cap))
 assert np.isfinite(f).all() and (f>0).all()
 return f,marks
