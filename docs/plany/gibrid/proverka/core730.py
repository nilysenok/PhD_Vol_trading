from core728 import PHI,H,NAMES,np,base
from core639 import optimize
from math import fsum
from scipy.linalg import svd
CH='ATM'
FAM={k:k+'R' for k in CH}
RULES='B XP T P OR U AR AL AC TR TL TC MR ML MC'.split()
def mask(axes,days):
 shape=(len(days),17)
 good=np.zeros(shape,bool);d=np.full(shape,np.datetime64('NaT','D'))
 windows=np.full(shape+(24,),np.nan)
 for i,(ds,y) in enumerate(axes):
  stop=ds.searchsorted(days)
  ix=np.flatnonzero(y[:stop[0]]>0)[:22]
  valid=(stop>=24)
  if len(ix)<22:valid[:]=False
  else:valid&=stop>ix[-1]+1
  pos=stop[valid,None]-np.arange(24,0,-1)
  a=y[pos]
  windows[valid,i]=a
  good[valid,i]=np.isfinite(a).all(1)&(a[:,:21]>0).all(1)&(a[:,21:]>=0).all(1)
  d[valid,i]=ds[pos[:,-1]]
 donors=(d[:,:,None]==d[:,None,:])&good[:,None,:]&~np.eye(17,dtype=bool)
 return good&(donors.sum(2)>=8),d,donors,windows
def target(axes,days,good,h):
 y=np.full(good.shape,np.nan)
 v=np.full(good.shape,np.datetime64('NaT','D'))
 for i,(ds,r) in enumerate(axes):
  rows=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  j=days.searchsorted(ds[rows[:-h]])
  keep=good[j,i]
  y[j[keep],i]=r[rows[h:][keep]]
  v[j[keep],i]=ds[rows[h:][keep]]
 use=(y>=0)&np.isfinite(y)
 assert (v[use]>np.broadcast_to(days[:,None],good.shape)[use]).all()
 return y,v,use
def features(m,z,plus,h):
 ok,d,donors,x=m
 _,_,_,_,_,_,(l,s,a,b,c,v)=z
 p=PHI**(h+1)
 before=np.exp(l+p*s+.5*(a+2*p*b+(c-v)*p*p))
 assert np.isfinite(before).all() and (before>0).all() and (plus>0).all()
 u=(plus-before)/(plus+before)
 live=ok|donors.any(1)
 assert np.isfinite(x[live]).all()
 B=np.ones_like(u);B[live]=x[live,:21].mean(1)
 assert (B>0).all()
 y=np.where(live[:,:,None],x[:,:,21:],1.)
 b2,b1,b=np.moveaxis((y-B[:,:,None])/(y+B[:,:,None]),2,0)
 def peer(v):return np.where(donors,v[:,None,:],0.).sum(2)/np.maximum(1,donors.sum(2))
 market=peer(b);delay=peer(b1)
 out=np.stack([u,b,abs(b),b1,abs(b1),b2,abs(b2),market,abs(market),(plus-B)/(plus+B),u*abs(b),u*abs(b1),u*b*b1,u*b*b2,u*b*market,u*b*delay],axis=2)
 out[~ok]=0.
 return out
def projection(mem):
 if not mem:
  return np.zeros((17,16)),np.zeros(17,int),np.zeros((16,10)),[dict(rule=rule,training_days=0,n=0,last='',theta=0.,rank=0,rms=0.,bound=0.,kkt=0.,identified=0) for rule in RULES[5:]]
 s,i,v,y,X=map(np.concatenate,zip(*mem))
 dates,ix,count=np.unique(s,return_counts=True,return_inverse=True)
 w=1/count[ix];root=np.sqrt(w)
 ns=np.bincount(i,minlength=17)
 means=np.zeros((17,16))
 for k in range(17):
  use=i==k
  if ns[k]:means[k]=np.average(X[use],axis=0,weights=w[use])
 x=X-means[i]
 pars=[];W=np.zeros((16,10))
 for j,rule in enumerate(RULES[5:]):
  idx=0 if rule=='U' else 10+2*CH.index(rule[0])+int(rule[1]=='L')
  direction=np.eye(16)[idx].copy()
  rank=0
  if rule[-1] in 'RL':
   p=10+int(rule[0]!='A')
   u,d,vt=svd(x[:,:p]*root[:,None],full_matrices=False,lapack_driver='gesvd')
   rank=int((d>d[0]*1.e-10).sum())
   coef=np.einsum('ji,j->i',vt[:rank],np.einsum('ij,i->j',u[:,:rank],root*x[:,idx])/d[:rank])
   direction[:p]-=coef
  r=np.einsum('ij,j->i',x,direction)
  rms=np.sqrt(fsum(w*r*r)/len(dates))
  enabled=rms>1.e-10 and len(dates)>=22
  theta=limit=error=0.
  if enabled:
   zn=r/rms
   if rank:assert np.max(abs(np.einsum('ij,i->j',x[:,:p],w*zn)))<1.e-7
   assert np.max(abs(np.bincount(i,weights=w*zn)))<1.e-7
   theta,limit,error=optimize(zn,w,y)
   W[:,j]=direction*theta/rms
  pars.append(dict(rule=rule,training_days=len(dates),n=len(y),last=str(v.max()),theta=theta,rank=rank,rms=rms,bound=limit,kkt=error,identified=int(enabled)))
 return means,ns,W,pars
def issue(X,F,ok,solution):
 means,ns,W,pars=solution
 values=np.einsum('tni,ij->tnj',X-means,W)
 values[~(ok&(ns>0))]=0.
 result=F[:,:,None]/(1.+np.clip(values,-.5,.5))
 return result,(abs(values)>.5).sum((0,1))
