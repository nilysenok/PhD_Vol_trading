"""K671: segment evidence and prefix partition via integrated end hazards."""
from core660 import *
from core664 import statuses
import pandas as pd
def survive(n,h):
 return ((n+21)*(n+22))/((n+21+h)*(n+22+h))
def labels(raw,end):
 d,i=statuses(raw,end)
 k=(i==1).sum(1)[:,None]-(i==1)
 u=(i<0).sum(1)[:,None]-(i<0)
 b=np.where(k>=8,1,np.where(k+u<8,0,-1))
 x=np.where((b>=0)&(i>=0),2*b+i,-1)
 steps=[]
 for j,name in enumerate(NAMES):
  sub=raw[(raw.ticker==name)&(raw.date<pd.Timestamp(end))].sort_values('date')
  pos=d.searchsorted(sub.date.to_numpy('datetime64[D]'))
  y=np.rint(sub.rv.fillna(0).to_numpy()*1.e12).astype(np.int64)
  z=i[pos,j]
  big=np.full(len(z),-1);exc=np.zeros(len(z))
  for t in np.flatnonzero(z==1):
   assert t>=22 and 22*int(y[t])>sum(map(int,y[t-22:t]))
   D=sum(map(int,y[t-22:t]));top=22*int(y[t])
   assert D>0
   big[t]=int(top>2*D);exc[t]=(top-D)/D
   assert exc[t]>0 and np.isfinite(exc[t])
  a0=np.where(x[pos,j]//2==0,z,-1);a1=np.where(x[pos,j]//2==1,z,-1)
  start=np.flatnonzero(z>=0)
  t=int(start[0]) if len(start) else len(z)
  steps.append((pos[t:],np.column_stack((z,big,a0,np.where(a0==1,big,-1),a1,np.where(a1==1,big,-1),exc))[t:]))
 return d,x,steps
def logdensity(m,t,z):
 return np.log(2+m)-np.log1p(t)-(3+m)*np.log1p(z/(1+t))
def filterpath(rows,endonly=False,trace=None):
 n=len(rows)
 out=np.zeros((n,len(H),18))
 counts=np.vstack([np.zeros((1,12),int),np.cumsum(np.column_stack((rows[:,:6]==1,rows[:,:6]==0)),axis=0)])
 prefix=np.zeros((n+1,13))
 age=np.arange(1,n+1)
 reset=np.column_stack([np.tile(2/(age[:,None]+23),(1,10)),np.full((n,3),1/23)])
 logrun=np.column_stack([np.tile(np.log(survive(1,age[:,None]-1)),(1,10)),np.tile((age[:,None]-1)*np.log(22/23),(1,3))])
 fact=np.r_[0.,np.cumsum(np.log(np.arange(1,n+3,dtype=float)))]
 steps=np.array(H)+1;W=survive(age[:,None],steps)
 assert (W>0).all() and (W<=1).all()
 base=np.array([.5,.5,.5,.5,.5,.5,1.])
 # One mark density evidence per candidate start, shared between V and L's mark.
 totals=np.zeros(n);evidence=np.zeros(n);freq=np.zeros(n)
 for t in range(1,n+1):
  suff=counts[t]-counts[t-1::-1]
  pos=suff[:,:6];neg=suff[:,6:];size=pos+neg
  ll=fact[pos]+fact[neg]-fact[size+1]
  if rows[t-1,1]>=0:
   z=rows[t-1,6];assert z>0 and np.isfinite(z)
   evidence[:t]+=logdensity(freq[:t],totals[:t],z)
   totals[:t]+=z;freq[:t]+=1
  assert (pos[:,0]==freq[t-1::-1]).all()
  integrated=evidence[t-1::-1]
  joint=np.column_stack((ll[:,0]+ll[:,1],ll[:,0]+integrated,ll[:,2:].sum(1)))
  logp=prefix[t-1::-1]+logrun[:t]+np.column_stack((joint,ll,integrated,joint))
  peak=logp.max(0);mix=np.exp(logp-peak)
  logpost=logp-peak-np.log(mix.sum(0));wt=np.exp(logpost)
  assert (wt>0).all() and np.max(np.abs(wt.sum(0)-1))<=1.e-12
  prefix[t]=peak+np.log(np.sum(mix*reset[:t],axis=0))
  if endonly and t<n:continue
  mu=np.column_stack(((pos+1)/(size+2),(1+totals[t-1::-1])/(1+freq[t-1::-1])))
  p,q,p0,q0,p1,q1,m=mu.T
  delta=np.column_stack((p*q-.25,p*m-.5,p1*q1-p0*q0))
  if trace is not None:trace.append((logpost.copy(),mu.copy()))
  val=out[t-1].reshape(3,3,6)
  integrate=lambda a:np.einsum('ij,ik->jk',W[:t],a)
  direct=wt[:,:3]*delta
  val[:,:,0]=integrate(direct)
  P,Q,P0,Q0,P1,Q1,M=(base+integrate(wt[:,3:10]*(mu-base))).T
  val[:,:,1]=np.column_stack((P*Q-.25,P*M-.5,P1*Q1-P0*Q0))
  val[:,:,2]=direct.sum(0)
  val[:,:,3]=delta[-1]
  val[:,:,4]=((22/23)**steps[:,None])*(wt[:,10:]*delta).sum(0)
  death=integrate(wt[:,:3]);assert (death>0).all()
  for j,terms in enumerate([[(0,1)],[(0,6)],[(4,5),(2,3)]]):
   z=integrate(wt[:,j,None]*mu)
   val[:,j,5]=sum((-1)**k*(z[:,a]*z[:,b]/death[:,j]-death[:,j]*base[a]*base[b]) for k,(a,b) in enumerate(terms))
 assert np.isfinite(out).all()
 return out
def fullpath(raw,end,short=False):
 ds,x,steps=labels(raw,end)
 X=np.zeros((len(ds),17,3,19))
 n=np.zeros((len(ds),17,6),int)
 for j,(pos,labs) in enumerate(steps):
  if not len(pos):continue
  X[pos,j,:,:18]=filterpath(labs,short)
  n[pos,j]=labs[:,:6]>=0
 n=np.cumsum(n,axis=0)
 X[x<0]=0
 X[:,:,:,18]=(x>=0)[:,:,None]
 return ds,x,n,X
def cutpath(raw,days,f,verify=True):
 ds,x,n,X=f
 idx=ds.searchsorted(days)-1
 assert (idx>=0).all() and (ds[idx]<days).all()
 if verify:
  for s,d in zip(days[[0,-1]],idx[[0,-1]]):
   sub=raw.loc[raw.date<pd.Timestamp(s)].copy()
   di,xi,ni,yi=fullpath(sub,s,True)
   for a,b in [(ds,di),(x,xi),(n,ni)]:np.testing.assert_array_equal(a[:d+1],b)
   np.testing.assert_array_equal(X[d],yi[-1])
 return ds[idx],x[idx],n[idx],{h:X[idx,:,i] for i,h in enumerate(H)}
