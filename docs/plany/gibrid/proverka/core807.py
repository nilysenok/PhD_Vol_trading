from core798 import np,NAMES,BAD
from math import isqrt,fsum
def rounded(num,Q):
 k=isqrt(num*num//Q)
 gap=4*num*num-(2*k+1)**2*Q
 return k+int(gap>0 or (gap==0 and k%2))
def keys(r):
 out=[]
 for a in r.tolist():
  Q=sum(u*u for u in a)
  out.append([rounded(abs(v)*10**12,Q) for v in a])
 return np.array(out,dtype=np.int64).reshape(-1,50)
def grid(d,t,p):
 assert (np.diff(t)>np.timedelta64(0,'m')).all() and (p>0).all() and np.isfinite(p).all()
 td=t.astype('datetime64[D]');m=(t-td)/np.timedelta64(1,'m')
 j=(m>=600)&(m<=1100)&(m%10==0)&(td!=BAD)
 rows=d.searchsorted(td[j]);np.testing.assert_equal(d[rows],td[j])
 y=np.zeros((len(d),51));y[rows,((m[j]-600)/10).astype(int)]=p[j]
 ok=y.min(1)>0
 r=np.zeros((len(d),50),dtype=np.int64)
 q=y[ok]
 r[ok]=np.rint(1.e10*np.log(q[:,1:]/q[:,:-1]))
 np.testing.assert_equal(r[ok]==0,q[:,1:]==q[:,:-1])
 return ok,r
def query(s,d,obs):
 ok,r=obs
 a=d.searchsorted(s)-1;z=np.zeros((len(s),54),'<i8');z[:,0]=-1
 if not len(d):return z
 z[a>=0,0]=d[a[a>=0]].astype('int64')
 live=ok&r.any(1)
 z[(a>=0)&ok[a],1]=1;z[(a>=0)&live[a],1]=2
 idx=np.flatnonzero(live)
 n=idx.searchsorted(a)
 m=np.flatnonzero((z[:,1]==2)&(n>=22))
 history=idx[n[m,None]-np.arange(22,0,-1)]
 if len(m):
  u,j=np.unique(history.ravel(),return_inverse=True)
  code=keys(r[u])[j].reshape(len(m),1100)
  z[m,2]=np.partition(code,989,axis=1)[:,989]
  z[m,1]=3;z[m,4:]=r[a[m]]
 return z
def panel(s,bank):
 z=np.stack([query(s,d,g) for d,g in bank],axis=1)
 mask=z[:,:,1]==3
 same=(z[:,:,0,None]==z[:,None,:,0])&mask[:,:,None]&mask[:,None,:]
 z[:,:,3]=same.sum(2)-mask
 return z
def metrics(z):
 rows,i=np.nonzero(z[:,:,1]==3)
 out=np.zeros((*z.shape[:2],8))
 if not len(i):return out
 r=z[rows,i,4:];t=keys(r)>z[rows,i,2,None]
 neg=r<0;pos=r>0;w=r.astype(float)**2;w/=w.sum(1,keepdims=True)
 n=(w*neg).sum(1);m=(w*t).sum(1);a=(w*neg*t).sum(1)
 interior=np.minimum.reduce([a,n-a,m-a,1-n-m+a])>1.e-12
 g=neg*(t-m[:,None])
 middle=np.arange(50).reshape(5,10)[:,1:-1].ravel()
 R=(w[:,middle]*g[:,middle]*(pos[:,middle+1].astype(int)-pos[:,middle-1])).sum(1)
 d=z[:,:,0];peer=z[rows,i,3]
 q=np.zeros((*d.shape,50))
 q[rows,i]=g
 same=(d[rows]==d[rows,i,None])&(z[rows,:,1]==3)&(i[:,None]!=np.arange(17))
 np.testing.assert_equal(peer,same.sum(1))
 b=np.einsum('ij,ijk->ik',same.astype(float),q[rows])/np.maximum(1,peer[:,None])
 b[peer<9]=0;b=b.reshape(-1,5,10)
 b-=b.mean(axis=2,keepdims=True)
 h=(w*neg*t).reshape(-1,5,10)
 S=(h*b).sum((1,2));D=(h*np.roll(b,1,axis=2)).sum((1,2))
 out[rows,i]=np.stack([n,m,a,a-n*m,R,S,D,interior],1)
 return out
def count(z,y):
 status=z[:,1];p,q,u,v=(int((status==k).sum()) for k in range(4))
 c=int((z[:,3]>=9).sum())
 n,t,a,A,R,S,D,it=y.T
 freq=lambda x:int((x>1.e-12).sum())
 diff=abs(S-D)
 row=dict(days=len(z),missing=p,flat=q,cold=u,live=v,common=c,interior=int(it.sum()),ap=freq(A),an=freq(-A),rp=freq(R),rn=freq(-R),sp=freq(S),sn=freq(-S),changed=freq(diff))
 row.update(dict(zip(list('ntaARSD')+['absA','absR','absS','absDiff'],map(fsum,[n,t,a,A,R,S,D,abs(A),abs(R),abs(S),diff]))))
 return row,np.array([v>=22 and it.any() and freq(A)>0 and freq(-A)>0,v>=22 and freq(R)>0 and freq(-R)>0,c>=22 and freq(S)>0 and freq(-S)>0 and freq(diff)>0])
