"""K677. Between-group timing and residual timing in each mass band."""
from core673 import *
def split_time(q):
 q=np.ascontiguousarray(q)
 n,m=q.shape
 assert m>1 and (q>0).all() and q.dtype.kind in 'iu'
 total=q.sum(1)
 high=(m*q>total[:,None]);H=high.sum(1)
 u=(2*np.arange(m)-(m-1))/(m-1)
 b=q.astype(float)
 centers=[];parts=[]
 for subset in (high,~high):
  count=subset.sum(1)
  avg=np.divide((b*subset).sum(1),count,out=total/m,where=count>0)
  centers.append(avg)
  parts.append(((b-avg[:,None])*subset*u).sum(1)/total)
 s=(u*high).sum(1)*(centers[0]-centers[1])/total
 t=(u*b).sum(1)/total
 t[H==0]=0
 g=np.square(b/total[:,None]).sum(1)
 ans=np.column_stack([s,*parts,t,g])
 assert np.isfinite(ans).all() and (abs(t)<=1+1e-12).all()
 assert (abs(ans[:,:3].sum(1)-t)<=1e-12).all()
 return H,ans
def timing(o,days,h,price):
 assert np.isfinite(price).all() and (price>0).all()
 idx=o.d.searchsorted(days)-1
 X=np.zeros((len(days),17,19))
 vals=np.zeros((len(days),17,5))
 pars=[];pairs=[]
 for i,pos in enumerate(o.positions):
  pair=sample(o,days[0],i);pairs.append(pair)
  count=np.bincount(2*pair[2]+pair[3],minlength=4)
  active=(idx>=0)&o.valid[idx,i]
  d=idx[active];loc=pos.searchsorted(d)
  assert np.all(loc>=22) and np.array_equal(pos[loc],d)
  q=o.q[pos[loc[:,None]+np.arange(-22,0)],i]
  assert np.all(q>0),'Q=0 changes K676 mask'
  H,S=split_time(q)
  _,other=split_time(q[:,np.r_[0:22:2,1:22:2]])
  np.testing.assert_allclose(S[:,4],other[:,4],atol=1.e-14)
  N=o.N[d,i]
  np.testing.assert_equal(N,q.sum(1)/22)
  u=o.q[d,i]
  delta=(u-N)/(u+N)
  z=np.empty((len(d),3,6))
  z[:,:,0]=S[:,:3];z[:,:,4]=other[:,:3]
  z[:,:,1:4]=np.column_stack([np.log(price[active,i]*1.e12/N),delta,S[:,4]])[:,None,:]
  z[:,:,5]=S[:,3,None]
  vals[active,i]=S
  X[active,i,:18]=z.reshape(len(d),18);X[active,i,18]=1
  pars.append(SimpleNamespace(count=count,ok=count.min()>0,ready=len(d),minH=min(H,default=0),maxH=max(H,default=0),singleH=sum(H==1),singleD=sum(H==21),error=max(abs(S[:,:3].sum(1)-S[:,3]),default=0.),peakT=max(abs(S[:,3]),default=0.)))
 if not all(q.ok for q in pars):X[:]=0;vals[:]=0
 return pairs,pars,X,vals
