"""K660. Direct 51-by-51 coupling, independently of any factorization."""
from core592 import H,NAMES,axis,np,fsum
from core597 import gains
RULES='B XP T P OR R K A V C D Z H I L'.split()
M=RULES[5:]
task=np.arange(51)
hh=task//17
ii=task%17
same_i=ii[:,None]==ii
same_h=hh[:,None]==hh
K=(1.+same_i+same_h+np.eye(51))/4
def psi(u):
 return np.stack((u,u*u),-1)/np.sqrt(2)
def kron(x,y):
 return (x[...,None]*y[...,None,:]).reshape(x.shape[:-1]+(-1,))
def features(F):
 assert np.isfinite(F).all() and (F>0).all()
 def sat(a,b):return np.tanh(np.log(a/b))
 u=sat(F[:,:,2],F[:,:,1]);v=sat(F[:,:,0],F[:,:,1]);w=(u-v)/2
 z=np.tile(sat(F[:,34:,1],F[:,:17,1]),(1,3))
 a=np.concatenate([np.ones(u.shape+(1,)),psi(u),psi(v),psi(z)],2)/2
 X=np.concatenate([np.stack([u,v,z,w],2),a,kron(psi(u),psi(v)),kron(psi(w),psi(z))],2)
 assert np.max((X[:,:,4:]**2).sum(2))<=3+1.e-14
 return X
def map15(X,m):
 x=X[...,4:]/np.sqrt(3)
 if m=='K':x[...,1:]=0
 if m=='A':x[...,7:]=0
 if m=='V':x[...,7:11]=0
 if m=='C':x[...,11:]=0
 if m=='D':
  x[...,11:13]=psi(X[...,3])/np.sqrt(3)
  x[...,13:]=0
 if m=='Z':
  x[...,5:7]=0
  x[...,11:]=0
 return x
def matrix(m):
 if m=='H':return K*same_h
 if m=='I':return K*same_i
 if m=='L':return K[17*hh+(ii+1)%17]
 return K
def weight(y):
 valid=np.isfinite(y)&(y>=0)
 ok=valid.reshape(len(y),3,17)
 rows=ok.sum(2,keepdims=True)
 days=(rows>0).sum(0,keepdims=True)
 p=ok/(3*np.maximum(rows,1)*np.maximum(days,1))
 return p.reshape(y.shape),int(days.min()),valid.sum(0)
def train(X,y,F):
 p,N,n=weight(y)
 e=np.where(p>0,y/F-1,0.)
 ok=bool(N>=22 and min(n)>0)
 mag=fsum((p*abs(e)).ravel())
 t=1/(5*(1+22/N+mag)) if ok else 0.
 G={};proj={};parts=None
 for m in M:
  x=map15(X,m)
  mom=np.einsum('dt,dtj->tj',p*e,x) if m in 'RKAVCDZ' else raw
  if m=='R':
   raw=mom
   if ok:assert abs(p.sum()-1)<1.e-13
  G[m]=np.einsum('ij,jk->ik',matrix(m),mom)
  proj[m]=dots(G[m],x)
  if m=='R':parts=pieces(G[m],x)
 def rms(x):return np.sqrt(np.sum(p*x*x))
 size={m:rms(proj[m]) for m in M}
 cos={m:(p*proj[m]*proj['R']).sum()/(size[m]*size['R']) if size[m]*size['R'] else 0. for m in M}
 comp=np.array([rms(r) for r in parts])
 norm=(G['R']*raw).sum()
 assert abs((p*e*proj['R']).sum()-norm)<=1e-12*(1+abs(norm))
 assert abs(t*proj['R']).max(initial=0)<=.2
 return dict(p=p,e=e,N=N,n=n,ok=ok,mag=mag,t=t,raw=raw,G=G,size=size,cos=cos,comp=comp,norm=norm,proj=proj)
def dots(g,x):
 return np.einsum('tj,dtj->dt',g,x)
def pieces(g,x):
 return np.asarray([dots(g[:,k:r],x[:,:,k:r]) for k,r in [(0,7),(7,11),(11,15)]])
def rho(d):
 small=abs(d)<1.e-4
 out=d-np.log1p(d)
 a=d[small]
 out[small]=a**2*(.5-a*(1/3-a*(.25-a*(.2-a/6))))
 assert (out>=0).all() and (out<=25*d*d/32+1.e-25).all()
 return out
def issue(path,fit):
 X=features(path);F=path[:,:,1]
 out=[path];t=fit['t']
 for m in M:
  x=map15(X,m);g=fit['G'][m]
  z=-t*dots(g,x)
  assert (abs(z)<=.2).all()
  out.append((F/(1.+z))[:,:,None])
 parts=t*pieces(fit['G']['R'],map15(X,'R'))
 pred=np.concatenate(out,axis=2)
 assert np.isfinite(pred).all() and (pred>0).all()
 return pred,parts
