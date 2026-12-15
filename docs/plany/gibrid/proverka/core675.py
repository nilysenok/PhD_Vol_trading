"""K678. Independent same-date peer samples and unordered donor pairs."""
from core673 import *
def marks(x):
 edge=np.partition(x,-2,axis=-1)[...,-2,None]
 above=x>edge
 tied=x==edge
 return above+tied*((2-above.sum(-1,keepdims=True))/tied.sum(-1,keepdims=True))
def profiles(person,others,eligible):
 p=person/person.sum(-1,keepdims=True)
 w=others/others.sum(-1,keepdims=True)
 n=eligible.sum(1)
 active=eligible[:,:,None]
 m=(active*w).sum(1)/n[:,None]
 assert max(np.max(abs(p.sum(1)-1),initial=0),np.max(abs(m.sum(1)-1),initial=0),np.max(abs(w.sum(-1)-1),initial=0))<=1.e-12
 u=m-1/person.shape[1];z=p-m
 S=np.square(u).sum(1);V=np.square(z).sum(1);D=2*(u*z).sum(1)
 a=marks(person);b=marks(others)*active
 prev=np.zeros_like(a);total=np.zeros_like(a)
 for j in range(others.shape[1]):
  total+=prev*b[:,j]
  prev+=b[:,j]
 A=(a*total).sum(1)/(n*(n-1))-(2/person.shape[1])**2
 G=(p*p).sum(1);C=((w*w).sum(2)*eligible).sum(1)/n
 return np.column_stack((S,V,A,D,G,C))
def shift(w):
 shift=np.arange(1,w.shape[1]+1)
 gather=(np.arange(w.shape[2])-shift[:,None])%w.shape[2]
 return np.ascontiguousarray(w[:,np.arange(len(shift))[:,None],gather])
def donors(o,i,d):
 pos=o.positions[i];loc=pos.searchsorted(d)
 assert np.all(loc>=22) and np.array_equal(pos[loc],d)
 idx=pos[loc[:,None]+np.arange(-22,0)]
 q=np.ascontiguousarray(o.q[idx,i])
 others=np.delete(np.arange(17),i)
 # Shape order is fixed before subsets are applied.
 qj=np.ascontiguousarray(o.q[idx][:,:,others].transpose(0,2,1))
 ok=(o.clean[idx][:,:,others].all(1)&(qj>0).all(2))
 return q,np.where(ok[:,:,None],qj,1),ok,(ok*(1<<others)).sum(1)
def cohort(o,days,h,price):
 assert np.isfinite(price).all() and (price>0).all()
 idx=o.d.searchsorted(days)-1
 X=np.zeros((len(days),17,19))
 vals=np.zeros((len(days),17,8))
 pars=[];pairs=[]
 for i in range(17):
  pair=sample(o,days[0],i);pairs.append(pair)
  count=np.bincount(2*pair[2]+pair[3],minlength=4)
  active=(idx>=0)&o.valid[idx,i]
  d=idx[active]
  q,qj,ok,mask=donors(o,i,d)
  n=ok.sum(1)
  assert (q>0).all() and (n>=8).all(),'K678 §11 masked window'
  S=profiles(q,qj,ok);alt=profiles(q,shift(qj),ok)
  np.testing.assert_allclose(S[:,4:],alt[:,4:],atol=1.e-14)
  N=o.N[d,i]
  np.testing.assert_equal(N,q.sum(1)/22)
  u=o.q[d,i]
  delta=(u-N)/(u+N)
  z=np.empty((len(d),3,6))
  z[:,:,0]=S[:,:3];z[:,:,4]=alt[:,:3]
  z[:,:,1:4]=np.column_stack([np.log(price[active,i]*1.e12/N),delta,S[:,4]])[:,None,:]
  z[:,:,5]=S[:,5,None]
  vals[active,i]=np.column_stack([S,n,mask])
  X[active,i,:18]=z.reshape(len(d),18);X[active,i,18]=1
  errors=abs(1/22+S[:,0]+S[:,1]+S[:,3]-S[:,4])
  cs=abs(S[:,3])-2*np.sqrt(S[:,0]*S[:,1])
  assert np.max(errors,initial=0)<1.e-12 and np.max(cs,initial=0)<1.e-12
  pars.append(SimpleNamespace(count=count,ok=count.min()>0,ready=len(d),minimum=min(n,default=0),maximum=max(n,default=0),negative=sum(S[:,3]<0),positive=sum(S[:,3]>0),error=np.max(errors,initial=0),cauchy=np.max(cs,initial=0)))
 if not all(q.ok for q in pars):X[:]=0;vals[:]=0
 return pairs,pars,X,vals
