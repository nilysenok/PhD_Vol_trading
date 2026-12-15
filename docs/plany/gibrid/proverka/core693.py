from core687 import *
from scipy.linalg import solve
from scipy.linalg.blas import dgemm
RULES=['B','XP','T','P','OR']+[a+b for a in 'SVA' for b in 'RLEGDC']+list('UKJ')
CODES=RULES[5:]
def pen(k):
 if k.endswith('G'):return 22*np.eye(4)
 return 22*np.kron(np.eye(17)-(0 if k.endswith('D') else 1/18),np.eye(4))
def design(w,k):
 x=w.copy()
 if k.endswith('E'):x[:,:,2:]=0
 if k.endswith('C'):x[:,:,1:]=0
 return x
def proj(x):return x-x.mean(1,keepdims=True)
def terms(k,r,b):
 n=r.shape[1];m=r.mean(axis=1,keepdims=True)
 pos=m>0
 den=np.where(pos,m,1.)
 if k in 'SJ':
  v=r*np.exp(-b)
  z=v.mean(1,keepdims=True)
  a=np.where(pos,z,1.)
  u=v/(n*a)
  scale=m if k=='J' else pos.astype(float)
  val=scale*(np.log(a/den)+b.mean(1,keepdims=True))
  g=scale*(1/n-u)
  H=scale[:,:,None]*(u[:,:,None]*(np.eye(n)-u[:,None,:]))
 elif k in 'VK':
  v=np.exp(b)
  z=v.mean(1,keepdims=True)
  u=v/(n*z)
  scale=m if k=='V' else pos.astype(float)
  p=r/(n*den)
  val=scale*(np.log(z)-(p*b).sum(1,keepdims=True))
  g=scale*(u-p)
  H=scale[:,:,None]*(u[:,:,None]*(np.eye(n)-u[:,None,:]))
 elif k=='U':
  val=(r*np.expm1(-b)+b).mean(1,keepdims=True)
  g=(1-r*np.exp(-b))/n
  H=(1/n-g)[:,:,None]*np.eye(n)
 else:
  assert k=='A'
  cost=np.exp((b[:,None,:]-b[:,:,None])/2)
  wt=cost*r[:,:,None]/(n*n)
  v1=wt.sum(1);v2=wt.sum(2)
  val=2*(v1.sum(1,keepdims=True)-m)
  g=v1-v2
  H=.5*((v1+v2)[:,:,None]*np.eye(n)-wt-wt.swapaxes(1,2))
 return val[:,0],g,H
def eval_at(code,x,r,z):
 n=len(r);P=pen(code);a=z.reshape(-1,4)
 b=proj(np.einsum('tni,ni->tn',x,np.broadcast_to(a,(17,4))))
 v,g,h=terms(code[0],r,np.zeros_like(b) if code.endswith('L') else b)
 if code.endswith('L'):
  t=np.einsum('tij,tj->ti',h,b)
  v+=((g+t/2)*b).sum(1);g+=t
 d=proj(g)
 H=proj(h)
 H-=H.mean(2,keepdims=True)
 grad=np.einsum('tni,tn->ni',x,d)
 if code.endswith('G'):
  rhs=grad.sum(0)
  M=np.einsum('tni,tnj->ij',x,np.einsum('tnm,tmj->tnj',H,x))
 else:
  rhs=grad.ravel()
  tmp=np.einsum('tnm,tmj->tnmj',H,x)
  mat=np.empty((17,4,68))
  for j in range(17):mat[j]=dgemm(1,x[:,j],tmp[:,j].reshape(n,68),trans_a=True)
  M=mat.reshape(68,68)
 penalty=np.einsum('ij,j->i',P,z)
 return v.sum()+.5*z.dot(penalty),rhs+penalty,M+P
def solve_one(k,w,r):
 z=np.zeros(4 if k.endswith('G') else 68)
 x=design(w,k)
 f,g,Hess=eval_at(k,x,r,z)
 scale=1+abs(g).max()
 for it in range(81):
  res=abs(g).max()/scale
  if res<=1.e-10:break
  assert it<(1 if k.endswith('L') else 80),(k,it,res)
  direction=solve(Hess,-g,assume_a='pos')
  slope=g.dot(direction)
  assert slope<0
  for j in range(41):
   step=2.**(-j)
   trial=z+step*direction
   ft,gt,Ht=eval_at(k,x,r,trial)
   assert all(np.isfinite(val).all() for val in (ft,gt,Ht))
   if ft<=f+.0001*step*slope+1e-13*(1+abs(f)):break
  else:raise ArithmeticError(k)
  z,f,g,Hess=trial,ft,gt,Ht
 b=np.broadcast_to(z.reshape(-1,4),(17,4))
 t=z if k.endswith('G') else np.zeros(4) if k.endswith('D') else b.sum(0)/18
 return b,t,res
def fit(r,w):
 if not len(r):return {k:(np.zeros((17,3,4)),np.zeros((3,4)),0.) for k in CODES}
 out={}
 for k in CODES:
  u=[solve_one(k,w[:,:,j],r[:,:,j]) for j in range(3)]
  out[k]=np.stack([b for b,t,e in u],1),np.stack([t for b,t,e in u]),max(e for b,t,e in u)
 return out
def actions(w,beta):
 raw=proj(np.einsum('tnhj,knhj->tnhk',w,beta))
 radius=np.max(abs(raw),axis=(1,2),keepdims=True)
 bound=np.log(2.)
 a=raw*(bound/np.maximum(radius,bound))
 for v in [raw,a]:assert np.isfinite(v).all() and abs(v.sum(1)).max()<1.e-9
 return a,np.broadcast_to(radius>bound,a.shape)
def issue(xp,t,beta):
 y,caps=actions(inputs(xp,t),beta)
 f=xp[:,:,:,None]*np.exp(y)
 assert np.isfinite(f).all() and (f>0).all()
 return f,caps
def compare_actions(sol,w):
 b=np.stack([sol[k][0] for k in CODES])
 v,_=actions(w,b)
 for ch in 'SVA':
  i=CODES.index(ch+'R')
  for code in [ch+k for k in 'LEGDC']+list('UKJ'):
   j=CODES.index(code)
   yield dict(channel=ch,control=code,maximum=abs(v[:,:,:,i]-v[:,:,:,j]).max(),db=abs(b[i]-b[j]).max())
