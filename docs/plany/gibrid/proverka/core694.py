from core693 import *
import core693 as prior
from scipy.special import expit
OLD={'U':'VR','K':'U','J':'SR'}
def partition(r,c):
 a=r.mean(1,keepdims=True)
 if c=='S':y=r*(np.maximum(0,a-1)/np.where(a>0,a,1))
 elif c=='V':y=np.maximum(r-1,0)
 else:
  assert c=='A'
  y=np.maximum(r-a,0)
 parts=np.stack([r-y,y])
 assert np.isfinite(parts).all() and (parts>=0).all()
 eq(parts.sum(0),r)
 return parts
def aggregate(w):
 return np.stack([np.ones(w.shape[0]),w[:,:,1].mean(1),w[:,:,3].mean(1),(w[:,:,2]**2).mean(1)],axis=1)
def gate_terms(z,x,v):
 h=np.einsum('ti,i->t',x,z)
 p=expit(h);total=v.sum(0)
 reg=np.array([0.,22.,22.,22.])
 val=total.dot(np.logaddexp(0,h))-v[1].dot(h)+.5*reg.dot(z*z)
 grad=np.einsum('ti,t->i',x,total*p-v[1])+reg*z
 M=np.einsum('ti,tj,t->ij',x,x,total*p*(1-p))+np.diag(reg)
 return val,grad,M
def gate(x,m,mode):
 if not len(x):return np.zeros(4),0.
 a=m.sum(0);pos=a>0
 if mode=='E':
  v=np.zeros_like(m)
  v[:,pos]=m[:,pos]/a[pos]*(a.sum()/pos.sum())
 else:v=m
 eq(a.sum(),v.sum())
 z=np.zeros(4);z[0]=np.log(v[1].sum()/v[0].sum())
 f,d,M=gate_terms(z,x,v)
 scale=1+abs(d).max()
 for it in range(81):
  res=abs(d).max()/scale
  if res<=1.e-10:return z,res
  assert it<80
  move=solve(M,-d,assume_a='pos')
  for j in range(41):
   rate=2.**(-j);t=z+rate*move
   val,g,Hess=gate_terms(t,x,v)
   assert all(np.isfinite(u).all() for u in (val,g,Hess))
   if val<=f+1.e-4*rate*d.dot(move)+1.e-13*(1+abs(f)):break
  else:raise ArithmeticError('gate')
  z,f,d,M=t,val,g,Hess
def evaluate(k,x,r,z):
 _,grad,hess=prior.eval_at(k,x,r,z)
 b=proj(np.einsum('tni,ni->tn',x,np.broadcast_to(z.reshape(-1,4),(17,4))))
 v=np.log1p(np.expm1(b).mean(1))*r.mean(1)-(r*b).mean(1)
 obj=v.sum()+.5*z.dot(np.einsum('ij,j->i',pen(k),z))
 return obj,grad,hess
def estimate_part(k,w,r):
 z=np.zeros(4 if k.endswith('G') else 68)
 x=design(w,k)
 f,g,Hess=evaluate(k,x,r,z)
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
   ft,gt,Ht=evaluate(k,x,r,trial)
   assert all(np.isfinite(val).all() for val in (ft,gt,Ht))
   if ft<=f+.0001*step*slope+1e-13*(1+abs(f)):break
  else:raise ArithmeticError(k)
  z,f,g,Hess=trial,ft,gt,Ht
 b=np.broadcast_to(z.reshape(-1,4),(17,4))
 t=z if k.endswith('G') else np.zeros(4) if k.endswith('D') else b.sum(0)/18
 return b,t,res
def solve_part(k,x,r):
 if not len(x):return np.zeros((17,4)),np.zeros(4),0.
 return solve_one(k,x,r)
def single(c,x,r):
 parts=partition(r,c);mass=parts.mean(2)
 assert not len(r) or min((mass>0).sum(1))>=2
 rho=mass.sum(1)/mass.sum() if len(r) else np.array([.5,.5])
 gates={m:gate(aggregate(x),mass,m) for m in 'RE'}
 maps={}
 for m in 'RGDC':
  maps[m]=[estimate_part('V'+m,x,part/q) if len(x) else solve_part('V'+m,x,part/q) for part,q in zip(parts,rho)]
 maps['L']=maps['E']=maps['R']
 return parts,mass,rho,gates,maps
def collect(r,w):
 for j,h in enumerate(H):
  x=w[:,:,j];v=r[:,:,j]
  for c in 'SVA':
   yield h,c,single(c,x,v)
  for c in OLD:
   yield h,c,solve_part(OLD[c],x,v)
def shapes():
 return np.zeros((21,2,17,3,4)),np.zeros((2,3,3,4)),np.zeros((3,3))
def store(params,h,c,sol):
 j=H.index(h);B,G,Q=params
 if c in OLD:
  B[CODES.index(c),0,:,j]=sol[0]
 else:
  a='SVA'.index(c)
  parts,mass,rho,gates,maps=sol
  Q[a,j]=rho[1]
  for i,m in enumerate('RE'):G[i,a,j]=gates[m][0]
  for m in maps:
   for p in (0,1):B[CODES.index(c+m),p,:,j]=maps[m][p][0]
def fit(r,w):
 params=shapes()
 for h,c,sol in collect(r,w):store(params,h,c,sol)
 return params
def actions(w,params):
 B,G,Q=params
 if not B.any():
  zero=np.zeros((*w.shape[:3],len(CODES)))
  return zero,zero,np.zeros_like(zero,dtype=bool)
 raw=proj(np.einsum('tnhj,knhj->tnhk',w,B[:,0]))
 raw1=proj(np.einsum('tnhj,knhj->tnhk',w,B[:,1]))
 def soft(x):
  p=np.exp(x-x.max(axis=1,keepdims=True))
  return p/p.sum(1,keepdims=True)
 X=np.stack([aggregate(w[:,:,j]) for j in range(3)],axis=1)
 weight=expit(np.einsum('thd,rahd->trah',X,G))
 for l,k in enumerate(CODES):
  if k in OLD:continue
  i='SVA'.index(k[0]);mode=k[-1]
  lamb=Q[i][None,None,:] if mode=='L' else weight[:,int(mode=='E'),i,None,:]
  v=soft(raw[:,:,:,l]);u=soft(raw1[:,:,:,l])
  mix=(1-lamb)*v+lamb*u
  assert np.all(mix>0)
  eq(mix.sum(1),np.ones((len(w),3)))
  raw[:,:,:,l]=proj(np.log(mix))
 radius=np.max(abs(raw),axis=(1,2),keepdims=True)
 cap=np.log(2.)
 clipped=raw*(cap/np.maximum(radius,cap))
 for a in raw,clipped:
  assert np.isfinite(a).all() and abs(a.sum(1)).max()<=1.e-9
 return raw,clipped,np.broadcast_to(radius>cap,raw.shape)
def issue(xp,t,beta):
 _,y,flags=actions(inputs(xp,t),beta)
 f=xp[:,:,:,None]*np.exp(y)
 assert np.isfinite(f).all() and (f>0).all()
 return f,flags
def compare_actions(sol,w):
 b,v,_=actions(w,sol)
 for ch in 'SVA':
  i=CODES.index(ch+'R')
  for code in [ch+k for k in 'LEGDC']+list('UKJ'):
   j=CODES.index(code)
   yield dict(channel=ch,control=code,maximum=abs(v[:,:,:,i]-v[:,:,:,j]).max(),raw=abs(b[:,:,:,i]-b[:,:,:,j]).max())
