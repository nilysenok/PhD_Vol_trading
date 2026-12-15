"""K679. Independent directional means and distinct pair sampling."""
from core673 import *
from core675 import donors
def direction(q,d):
 flag=(q.max(-1)!=q.min(-1))
 norm=np.sqrt((d*d).sum(-1))
 assert (norm[flag]>0).all()
 return np.divide(d,norm[...,None],out=np.zeros_like(d),where=flag[...,None])
def profiles(q,b,ok):
 u=1/q.shape[1];use=ok[:,:,None];n=ok.sum(1,keepdims=True)
 assert np.all(q>0) and np.all(b>0) and np.all(n>=2)
 p=q/q.sum(1,keepdims=True);pj=b/b.sum(2,keepdims=True)
 x=p-u;y=pj-u
 a=direction(q,x);v=direction(b,y)
 def avg(z):return (z*use).sum(1)/n
 def pair(z):
  w=z*use
  return (w.sum(1)**2-(w*w).sum(1))/(n*(n-1))
 S=(a*avg(v)).sum(1);V=pair(v).sum(1);H=(p*pair(pj)).sum(1)
 P=(x*avg(y)).sum(1);M=pair(y);Q=M.sum(1);Z=(x*M).sum(1)
 G=(p*p).sum(1);C=avg(pj*pj).sum(1)
 H0=u*u+u*(2*P+Q)
 out=np.column_stack([S,V,H,P,Q,Z,G,C])
 err=abs(H-H0-Z)
 bound=np.maximum.reduce([abs(S)-1,abs(V)-1,-H,H-1,np.zeros(len(H))])
 assert np.isfinite(out).all() and (err<=1.e-12).all() and (bound<=1.e-12).all()
 return out,H0,err,bound
def cohort(o,days,h,price):
 assert np.isfinite(price).all() and (price>0).all()
 idx=o.d.searchsorted(days)-1
 X=np.zeros((len(days),17,19))
 vals=np.zeros((len(days),17,10))
 pars=[];pairs=[]
 for i in range(17):
  pair=sample(o,days[0],i);pairs.append(pair)
  count=np.bincount(2*pair[2]+pair[3],minlength=4)
  active=(idx>=0)&o.valid[idx,i]
  d=idx[active]
  q,qj,ok,mask=donors(o,i,d)
  n=ok.sum(1)
  assert (q>0).all() and (n>=8).all(),'K679 §11 masked window'
  S,H0,errors,cs=profiles(q,qj,ok)
  N=o.N[d,i]
  np.testing.assert_equal(N,q.sum(1)/22)
  u=o.q[d,i]
  delta=(u-N)/(u+N)
  z=np.empty((len(d),3,6))
  z[:,:,0]=S[:,:3];z[:,:,4]=np.column_stack([S[:,3:5],H0])
  z[:,:,1:4]=np.column_stack([np.log(price[active,i]*1.e12/N),delta,S[:,6]])[:,None,:]
  z[:,:,5]=S[:,7,None]
  vals[active,i]=np.column_stack([S,n,mask])
  X[active,i,:18]=z.reshape(len(d),18);X[active,i,18]=1
  pars.append(SimpleNamespace(count=count,ok=count.min()>0,ready=len(d),minimum=min(n,default=0),maximum=max(n,default=0),negative=sum(S[:,5]<0),positive=sum(S[:,5]>0),error=np.max(errors,initial=0),cauchy=np.max(cs,initial=0)))
 if not all(q.ok for q in pars):X[:]=0;vals[:]=0
 return pairs,pars,X,vals
