from core798 import np,NAMES,BAD
from math import isqrt,fsum
NA=-2**63
def rnd(a,b):
 v=isqrt(a//b);g=4*a-b*(2*v+1)**2
 return v+int(g>0 or (g==0 and v%2))
def keys(r):
 out=np.full((len(r),50,2),-1,np.int64)
 for i,row in enumerate(r.tolist()):
  u=[x for x in row if x!=NA];Q=sum(x*x for x in u);k=len(u)
  assert Q>0
  for j,x in enumerate(row):
   if x==NA:continue
   v=x*x*10**24
   out[i,j]=rnd(k*v,50*Q),rnd(v,Q)
 return out
def grid(d,t,p):
 assert (np.diff(t)>np.timedelta64(0,'m')).all() and (p>0).all() and np.isfinite(p).all()
 td=t.astype('datetime64[D]');m=(t-td)/np.timedelta64(1,'m')
 j=np.flatnonzero((m[1:]>=610)&(m[1:]<=1100)&(m[1:]%10==0)&(np.diff(t)==np.timedelta64(10,'m')))+1
 j=j[td[j]!=BAD]
 day=d.searchsorted(td[j]);np.testing.assert_equal(d[day],td[j])
 q=np.rint(1.e10*np.log(p[j]/p[j-1]))
 np.testing.assert_equal(q==0,p[j]==p[j-1])
 r=np.full((len(d),50),NA,dtype=np.int64)
 r[day,((m[j]-610)/10).astype(int)]=q
 assert (r!=NA).sum()==len(j)
 return r
def query(s,d,r):
 z=np.zeros((len(s),55),'<i8');z[:,0]=-1;z[:,5:]=NA
 if not len(d):return z
 a=d.searchsorted(s)-1;hit=a>=0;z[hit,0]=d[a[hit]].astype('int64');z[hit,5:]=r[a[hit]]
 z[:,2]=(z[:,5:]!=NA).sum(1)
 z[z[:,2]>0,1]=1
 live=((r!=NA)&(r!=0)).any(1)
 z[hit&live[a],1]=2
 idx=np.flatnonzero(live)
 n=idx.searchsorted(a)
 m=np.flatnonzero((z[:,1]==2)&(n>=22))
 history=idx[n[m,None]-np.arange(22,0,-1)]
 if len(m):
  u,j=np.unique(history.ravel(),return_inverse=True)
  code=keys(r[u])[j].reshape(len(m),1100,2)
  for t,v in zip(m,code):
   q=v[v[:,0]>=0];k=(9*len(q)-1)//10
   z[t,3:5]=np.partition(q,k,axis=0)[k];z[t,1]=3
 return z
def panel(s,bank):return np.stack([query(s,d,g) for d,g in bank],axis=1)
def external(mask,w,f,h,same):
 N=len(w)
 c=np.zeros_like(w);d=np.zeros_like(w);ok=np.zeros_like(mask)
 use=same
 for i in range(5):
  k=mask[:,i]
  peers=use[:,i,:];n=peers.sum(1)
  elig=(n>=9)&(k.sum(1)>=2)
  ok[:,i,:]=k&elig[:,None]
  b=np.einsum('ij,ijk->ik',peers.astype(float),f[:,i,:][h])/np.maximum(n,1)[:,None]
  u=(b-(b*k).sum(1,keepdims=True)/np.maximum(k.sum(1,keepdims=True),1))*ok[:,i,:]
  c[:,i,:]=u
  ix=np.where(k,np.arange(10),-1)
  prev=np.maximum.accumulate(ix,axis=1)[:,np.arange(-1,9)]
  prev=np.where(prev<0,ix.max(1,keepdims=True),prev)
  d[:,i,:]=np.take_along_axis(u,prev,axis=1)*ok[:,i,:]
 np.testing.assert_allclose(c.sum(2),0,atol=2e-15)
 np.testing.assert_allclose((c*c).sum(2),(d*d).sum(2),atol=2e-15)
 return c,d,ok
def metrics(z):
 rows,i=np.nonzero(z[:,:,1]==3)
 out=np.zeros((*z.shape[:2],14))
 if not len(i):return out
 r=z[rows,i,5:];obs=r!=NA
 flags=keys(r)>z[rows,i,None,3:5];t=flags[:,:,0];o=flags[:,:,1]
 x=np.where(obs,r,0);neg=x<0;pos=x>0
 w=x.astype(float)**2;w/=w.sum(1,keepdims=True)
 n=(w*neg).sum(1);m=(w*t).sum(1);a=(w*neg*t).sum(1)
 interior=np.minimum.reduce([a,n-a,m-a,1-n-m+a])>1.e-12
 A0=(w*o*(neg-n[:,None])).sum(1)
 j=np.arange(50).reshape(5,10)[:,1:-1].ravel()
 e=obs[:,j]&obs[:,j-1]&obs[:,j+1]
 ew=e*w[:,j];Z=ew.sum(1)
 te=np.divide((ew*t[:,j]).sum(1),Z,out=np.zeros_like(Z),where=Z>0)
 b=ew*neg[:,j]*(pos[:,j+1].astype(int)-pos[:,j-1])
 R=(b*(t[:,j]-te[:,None])).sum(1);R0=(b*(t[:,j]-m[:,None])).sum(1)
 np.testing.assert_allclose(R-R0,(m-te)*b.sum(1),atol=1.e-14)
 ids=np.full(z.shape[:2],-1);ids[rows,i]=np.arange(len(i))
 same=(z[rows,:,0]==z[rows,i,0,None])&(ids[rows]>=0)&(i[:,None]!=np.arange(17))
 def shape(x):return x.reshape(-1,5,10)
 mask=shape(obs);k=ids[rows]
 c,d,ok=external(mask,shape(w),shape(neg*(t-m[:,None])),k,same[:,None,:]&mask.all(2)[k].transpose(0,2,1))
 h=shape(w*neg*t)
 S=(h*c).sum((1,2));D=(h*d).sum((1,2))
 YS=(shape(w)*ok).sum((1,2));common=ok.any((1,2))
 assert (Z<=1+1e-12).all() and (YS<=1+1e-12).all()
 out[rows,i]=np.stack([n,m,a,a-n*m,A0,R,R0,S,D,Z,YS,interior,common,(t!=o).any(1)],1)
 return out
def count(z,y):
 status=z[:,1];p,q,u,v=(int((status==k).sum()) for k in range(4))
 n,t,a,A,A0,R,R0,S,D,Z,Y,it,common,tail=y.T
 freq=lambda x:int((x>1.e-12).sum())
 diff=abs(S-D);c=int(common.sum());triple=int((Z>0).sum())
 row=dict(days=len(z),missing=p,flat=q,cold=u,live=v,common=c,interior=int(it.sum()),ap=freq(A),an=freq(-A),rp=freq(R),rn=freq(-R),sp=freq(S),sn=freq(-S),changed=freq(diff),triple=triple,tail=int(tail.sum()),diffA=freq(abs(A-A0)),diffR=freq(abs(R-R0)))
 row.update(dict(zip('n t a A A0 R R0 S D Z YS absA absR absS absDiff'.split(),map(fsum,[n,t,a,A,A0,R,R0,S,D,Z,Y,abs(A),abs(R),abs(S),diff]))))
 return row,np.array([v>=22 and it.any() and freq(A)>0 and freq(-A)>0,triple>=22 and freq(R)>0 and freq(-R)>0,c>=22 and freq(S)>0 and freq(-S)>0 and freq(diff)>0])
