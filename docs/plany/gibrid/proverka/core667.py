"""K670: segment evidence and prefix partition via integrated end hazards."""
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
  big=np.full(len(z),-1)
  for t in np.flatnonzero(z==1):
   assert t>=22 and 22*int(y[t])>sum(map(int,y[t-22:t]))
   big[t]=int(22*int(y[t])>2*sum(map(int,y[t-22:t])))
  a0=np.where(x[pos,j]//2==0,z,-1);a1=np.where(x[pos,j]//2==1,z,-1)
  start=np.flatnonzero(z>=0)
  t=int(start[0]) if len(start) else len(z)
  steps.append((pos[t:],np.column_stack((z,big,a0,a1))[t:]))
 return d,x,steps
def filterpath(rows,endonly=False,trace=None):
 # Prefix mass at s = evidence through s-1 AND a reset before s.
 n=len(rows)
 out=np.zeros((n,len(H),18))
 counts=np.vstack([np.zeros((1,8),int),np.cumsum(np.column_stack((rows==1,rows==0)),axis=0)])
 prefix=np.zeros((n+1,2,3))
 age=np.arange(1,n+1)
 reset=np.column_stack((2/(age+23),np.full(n,1/23)))
 logrun=np.column_stack((np.log(survive(1,age-1)),(age-1)*np.log(22/23)))
 fact=np.cumsum(np.log(np.arange(1,n+3,dtype=float)))
 fact=np.r_[0.,fact]
 steps=np.array(H)+1
 W=survive(age[:,None],steps)
 plus=survive(age[:,None],steps+1)
 prior=np.zeros((3,3))
 for t in range(1,n+1):
  suff=counts[t]-counts[t-1::-1]
  pos=suff[:,:4];neg=suff[:,4:];size=pos+neg
  ll=fact[pos]+fact[neg]-fact[size+1]
  logp=prefix[t-1::-1]+logrun[:t,:,None]+np.stack([ll[:,0],ll[:,1],ll[:,2]+ll[:,3]],1)[:,None,:]
  peak=logp.max(0);mix=np.exp(logp-peak)
  logpost=logp-peak-np.log(mix.sum(0))
  wt=np.exp(logpost)
  assert (wt>0).all() and np.max(np.abs(wt.sum(0)-1))<=1.e-12
  prefix[t]=peak+np.log(np.sum(mix*reset[:t,:,None],axis=0))
  if endonly and t<n-1:continue
  mu=(pos+1)/(size+2)
  delta=np.column_stack([mu[:,0]-.5,mu[:,1]-.5,mu[:,3]-mu[:,2]])
  if trace is not None:trace.append((logpost.copy(),delta.copy()))
  direct=wt[:,0,:]*delta
  e=direct.sum(0)
  val=out[t-1].reshape(3,3,6)
  val[:,:,0]=np.einsum('ij,ik->jk',W[:t],direct)
  val[:,:,1]=prior
  val[:,:,2]=e
  val[:,:,3]=delta[-1]
  val[:,:,4]=((22/23)**steps[:,None])*(wt[:,1,:]*delta).sum(0)
  val[:,:,5]=np.einsum('ij,ik->jk',W[:t],wt[:,0,:])*e
  prior=np.einsum('ij,ik->jk',plus[:t],direct)
 assert np.isfinite(out).all()
 return out
def fullpath(raw,end,short=False):
 ds,x,steps=labels(raw,end)
 X=np.zeros((len(ds),17,3,19))
 n=np.zeros((len(ds),17,4),int)
 for j,(pos,labs) in enumerate(steps):
  if not len(pos):continue
  X[pos,j,:,:18]=filterpath(labs,short)
  n[pos,j]=labs>=0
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
