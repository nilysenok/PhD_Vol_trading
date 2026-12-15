from core747 import *
from scipy.linalg import solve
marks='MVH'
rules='B XP T P OR C MZ MI MS MO VZ VI VS VO HZ HI HS HO'.split()
def mapping(x):
 m=signals(x);z=signals(x[rest])
 w=np.zeros((3,17,17));w[:,I,J]=(z-m).T;w[:,J,I]=w[:,I,J]
 lap=(w.sum(2)[:,:,None]*np.eye(17)-w)/17
 return m,lap
def sync(mask,v):
 return mask[I]&mask[J]&(v[I]==v[J])
class Moments:
 def __init__(self):
  self.g=np.zeros((3,50));self.G=np.zeros((3,50,50));self.days=0
 def add(self,x,r,mask,v):
  sel=sync(mask,v)
  if not sel.any():return
  self.days+=1
  i,j=I[sel],J[sel];n=len(i)
  l=(r[i]-r[j])/(2*n);c=(r[i]+r[j])/(4*n)
  z,lap=mapping(x)
  assert (c>0).all()
  left=np.column_stack([D0[sel],x[i]-x[j],x[i]**2-x[j]**2])
  for k in range(3):
   t=np.column_stack([left,z[k]*D0[sel],np.einsum('ij,jk->ik',lap[k,i]-lap[k,j],Q)])
   self.g[k]+=np.einsum('ij,i->j',t,l)
   self.G[k]+=gram(t*np.sqrt(c)[:,None])
 def fit(self,ready):
  if not ready:return np.zeros((7,19))
  def step(k,l,h,a):
   b=self.g[k,l:h]-np.einsum('ij,j->i',self.G[k,l:h,:l],a)
   val=solve(self.G[k,l:h,l:h]+np.eye(h-l)*(22/17),b,assume_a='pos')
   coef=np.einsum('ij,j->i',Q,val[:16])
   val[:16]/=max(1.,8*abs(coef).max())
   val[16:]=np.clip(val[16:],-.125,.125)
   return val
  C=step(0,0,18,np.empty(0));rows=[C]
  for k in range(3):
   z=step(k,18,34,C)
   personal=step(k,34,50,np.r_[C,z])
   rows.extend((np.r_[z,0.,0.],np.r_[personal,0.,0.]))
  mat=np.stack(rows)
  return np.column_stack([np.einsum('ij,kj->ik',mat[:,:16],Q),mat[:,16:]])
def issue(x,par):
 u=par[0,:17]+par[0,17]*x+par[0,18]*x**2
 u-=u.mean()
 m,lap=mapping(x)
 out=[u]
 for k in range(3):
  z=u+m[k]*par[2*k+1,:17];beta=par[2*k+2,:17]
  d=np.einsum('ij,j->i',lap[k],beta)
  out+=[z,z+d,z+np.einsum('ij,j->i',lap[k],np.roll(beta,1)),z-d]
 a=np.stack(out,-1)
 assert np.isfinite(a).all() and abs(a.sum(0)).max()<1.e-12
 return a
def effect(b,y,w,v):
 linear=(w*(y-1)*b).sum()
 cost=(w*y*(np.expm1(-b)+b)).sum()
 _,j=np.unique(v,return_inverse=True)
 p=np.bincount(j,weights=w*(-y*np.expm1(-b)-b))
 gain=p.sum()
 assert abs(gain-linear+cost)<1.e-11 and cost>=-1.e-14
 return dict(linear=linear,cost=cost,gain=gain,dates=len(p),win=int((p>1.e-12).sum()),flips=int(((gain*(gain-p)<0)&(abs(gain)>1.e-12)&(abs(gain-p)>1.e-12)).sum()))
def paired(m,v,b,y):
 vals=[]
 for mask,day,add,r in zip(m,v,b,y):
  idx=sync(mask,day)
  if not idx.any():continue
  i,j=I[idx],J[idx]
  a=add[i]-add[j]
  vals.append([np.mean((r[i]-r[j])*a/2),np.mean((r[i]+r[j])*a*a/8)])
 return dict(days=len(vals),linear=np.mean(vals,axis=0)[0] if vals else 0.,cost=np.mean(vals,axis=0)[1] if vals else 0.)
