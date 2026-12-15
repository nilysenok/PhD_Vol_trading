"""K621. Delayed personal records and independent path-wise updates."""
from core616 import *
from collections import deque
RULES='B XP T P G OR OK OC RR RK RC HR HK HC'.split()
def prob(A):
 U=np.maximum(A,0.)
 return np.divide(U[...,1],U.sum(-1),out=np.full_like(U[...,1],.5,dtype=float),where=U.sum(-1)>0)
def margins(A,n):
 out=prob(A)
 out[:,0]=prob(A[:,0].sum(0))
 for j in range(len(n)):
  others=np.arange(len(n))!=j
  cnt=n[others].sum()
  if cnt:
   agg=A[others,3].sum(0)
   out[j,3]=prob(A[j,3]+agg*(np.sqrt(n[j])/cnt) if n[j] else agg)
 return out
def linear(y,b,f,p):
 g=(y/f-1)*b
 return np.stack([-p*g,(1-p)*g],axis=1)
class Filter:
 def __init__(self,h):
  self.h=h;self.A=np.zeros((17,4,2));self.n=np.zeros(17,int)
  self.last=np.full(17,np.datetime64('NaT'),dtype='datetime64[D]')
  self.buf=[deque() for _ in NAMES];self.prev=None
 def close(self,axes,now):
  if self.prev is None:return
  old,p,b,f=self.prev
  assert old<now
  for i,(ds,obs) in enumerate(axes):
   j=ds.searchsorted(old)
   if j>=len(ds) or ds[j]!=old:continue
   self.buf[i].append((old,p[i],b[i],f[i]))
   if len(self.buf[i])<=self.h:continue
   s,weight,gap,pred=self.buf[i].popleft()
   assert ds[j-self.h]==s and s<old
   if np.isnan(obs[j]):continue
   self.n[i]+=1;self.last[i]=old
   self.A[i]+=linear(obs[j],gap,pred,weight)
   self.A[i,2]=np.maximum(self.A[i,2],0.)
  assert np.isfinite(self.A).all()
 def issue(self,axes,days,B,X,T):
  out=[];profiles=[];edges=[]
  for k,s in enumerate(days):
   self.close(axes,s)
   if k in (0,len(days)-1):edges.append((self.n.copy(),self.last.copy()))
   p=margins(self.A,self.n)
   if k==0:frozen=p.copy()
   w=np.column_stack([p[:,0]]+[v for a in range(1,4) for v in (p[:,a],frozen[:,a],np.roll(p[:,a],-1))])
   profiles.append(w)
   b=np.log(T[k]/X[k])
   f=X[k,:,None]*np.exp(b[:,None]*np.column_stack([np.full(17,.5),w]))
   out.append(np.column_stack([B[k],X[k],T[k],f]))
   self.prev=(s,p.copy(),b.copy(),f[:,[1,2,5,8]].copy())
  out=np.stack(out);profiles=np.stack(profiles)
  assert (out>0).all() and np.isfinite(out).all() and (profiles>=0).all() and (profiles<=1).all()
  return out,profiles,edges
