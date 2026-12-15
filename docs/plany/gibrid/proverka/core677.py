"""K680. All triangular pairs on each distinct 22-date axis."""
from core673 import *
def collisions(w):
 w=np.ascontiguousarray(w,dtype=float)
 F=w.sum(-1);B=F*F;D=(w*w).sum(-1)
 R=2*(w[...,1:]*np.cumsum(w[...,:-1],axis=-1)).sum(-1)
 residual=abs(R+D-B)
 excess=np.maximum(0,np.maximum(-R,R-B*(21/22)))
 assert (residual<=1e-12).all() and (excess<=1e-12).all()
 return np.stack((R,F,B,D),-1),residual,excess
def profiles(raw):
 p=raw/raw.sum(1,keepdims=True)
 m=len(p);i,j=np.triu_indices(m)
 x,err,exc=collisions(p[i]*p[j])
 out=[]
 for k in range(m):
  g=(i==k)&(j==k);v=(i==k)^(j==k);a=(i!=j)&~v
  assert g.sum()==1 and v.sum()==m-1 and a.sum()==(m-1)*(m-2)//2
  out.append(np.stack([x[mask].mean(0) for mask in (g,v,a)],axis=-1).ravel())
 return np.stack(out),err.max(),exc.max()
def windows(o,idx):
 groups={}
 for i,axis in enumerate(o.positions):
  ready=np.flatnonzero((idx>=0)&o.valid[idx,i])
  u=idx[ready];k=axis.searchsorted(u)
  assert (k>=22).all() and np.array_equal(axis[k],u)
  for t,r in zip(ready,axis[k[:,None]+np.arange(-22,0)]):
   groups.setdefault(tuple(r),[]).append((t,i))
 out=np.zeros((len(idx),17,14));err=np.zeros(17);exc=err.copy()
 for key,rows in groups.items():
  ix=list(key)
  ids=np.flatnonzero((o.clean[ix]&(o.q[ix]>0)).all(axis=0))
  assert len(ids)>=9,'K680 support lost'
  mask=sum(1<<int(i) for i in ids)
  val,e,c=profiles(np.ascontiguousarray(o.q[ix][:,ids].T))
  for t,i in rows:
   assert mask&(1<<i) and o.q[ix,i].sum()/22==o.N[idx[t],i]
   out[t,i,:12]=val[ids.searchsorted(i)];out[t,i,12:]=len(ids)-1,mask^(1<<i)
   err[i]=max(err[i],e);exc[i]=max(exc[i],c)
 return out,err,exc
def cohort(o,days,h,price):
 assert np.isfinite(price).all() and (price>0).all()
 idx=o.d.searchsorted(days)-1
 X=np.zeros((len(days),17,19))
 vals,err,exc=windows(o,idx)
 pars=[];pairs=[]
 for i in range(17):
  pair=sample(o,days[0],i);pairs.append(pair)
  count=np.bincount(2*pair[2]+pair[3],minlength=4)
  active=(idx>=0)&o.valid[idx,i];d=idx[active]
  assert np.array_equal(active,vals[:,i,12]>=8)
  S=vals[active,i];n=S[:,12].astype(int)
  N=o.N[d,i];u=o.q[d,i]
  z=np.empty((len(d),3,6))
  z[:,:,0]=S[:,:3];z[:,:,4]=S[:,6:9];z[:,:,5]=S[:,9:12]
  z[:,:,1:4]=np.column_stack([np.log(price[active,i]*1.e12/N),(u-N)/(u+N),S[:,3]])[:,None,:]
  X[active,i,:18]=z.reshape(len(d),18);X[active,i,18]=1
  pars.append(SimpleNamespace(count=count,ok=count.min()>0,ready=len(d),minimum=min(n,default=0),maximum=max(n,default=0),minR=S[:,:3].min() if len(d) else -1,maxR=S[:,:3].max() if len(d) else -1,error=err[i],cauchy=exc[i]))
 if not all(q.ok for q in pars):X[:]=0;vals[:]=0
 return pairs,pars,X,vals
