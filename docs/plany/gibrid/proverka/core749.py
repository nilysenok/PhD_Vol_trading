from core747 import *
from scipy.linalg import svd,solve
from core746 import effect
marks='MVH'
rules='B XP T P OR MI MS MO MN VI VS VO VN HI HS HO HN'.split()
def design(x,q=Q):
 z=signals(x);v=signals(x[:,rest])
 d=q[I]-q[J]
 j=np.einsum('pi,spk,pl->ksil',A,v-z[:,None,:],d,optimize=True)/17
 x2=x*x
 own=np.stack((x-x.mean(1,keepdims=True),x2-x2.mean(1,keepdims=True)),2)
 t=np.broadcast_to(q,(len(x),)+q.shape)
 out=[]
 for k in range(3):
  f=np.concatenate([t,own,t*z[:,k,None,None],j[k]],axis=2)
  assert abs(f.sum(1)).max()<1.e-12
  out.append(f)
 return out
def mul(u,v):return np.einsum('...i,ij->...j',u,v,optimize=True)
def project_fit(f,w):
 a=np.sqrt(w)[:,None]*f
 t=a[:,:34];z=a[:,34:]
 l,s,r=svd(t,full_matrices=False,lapack_driver='gesvd')
 use=s*s>1.e-10*max(1.,s[0]**2)
 gamma=mul(r[use].T,mul(l[:,use].T,z)/s[use,None])
 e=z-mul(t,gamma)
 if use.all():assert abs(mul(t.T,e)).max()<1.e-8
 return dict(rank34=int(use.sum()),rank50=rank(gram(a)),sigma2=np.sum(e*e)/(16*w.sum())),gamma
def residual(f,model):
 z,g=model
 if z['sigma2']<=1.e-16:return np.zeros_like(f[...,34:])
 return (f[...,34:]-mul(f[...,:34],g))/np.sqrt(z['sigma2'])
def estimate(a,w,y):
 h=gram(np.sqrt(w)[:,None]*a)+22*np.eye(16)
 return solve(h,np.einsum('ij,i->j',a,w*(1-y)),assume_a='pos')
def actions(a,theta,q=Q):
 beta=np.einsum('ij,j->i',q,theta)
 false=np.einsum('ij,i->j',q,np.roll(beta,1))
 d=mul(a,np.stack((theta,false),axis=1))
 norms=np.sqrt((d*d).sum(1));L=np.minimum(.5,norms.min(1))
 L[L<=1.e-12]=0
 b=d*np.divide(L[:,None],norms,out=np.zeros_like(norms),where=norms>0)[:,None,:]
 np.testing.assert_allclose((b*b).sum(1),np.stack([L*L,L*L],1),rtol=0.,atol=1.e-14)
 assert abs(b.sum(1)).max()<1.e-10
 return np.concatenate([b,-b],axis=2),beta,int((L==0).sum()),int((L==.5).sum())
def history(records,cut):
 assert all(d<cut for d,*_ in records)
 if not records:return 0,0,np.empty(0),[None]*3,[({'rank34':0,'rank50':0,'sigma2':0.},None)]*3
 i=np.concatenate([r[1] for r in records]);w=np.concatenate([r[2] for r in records])
 feats=[np.concatenate([r[3][k] for r in records]) for k in range(3)]
 return round(w.sum()),len(np.unique(i)),w,feats,[project_fit(f,w) for f in feats]
def attach(mem,v,ok,t):
 j,i=np.nonzero(ok)
 if len(j):mem.append((v[ok].max(),i,1/np.bincount(j)[j],[a[ok] for a in t]))
