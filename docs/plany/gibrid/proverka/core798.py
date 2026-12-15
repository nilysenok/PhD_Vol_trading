from core592 import np,NAMES,BAD
from fractions import Fraction as F
from math import prod
def close(d,t,p):
 assert (t[1:]>t[:-1]).all() and (p>0).all() and np.isfinite(p).all()
 td=t.astype('datetime64[D]');slot=(t-td)/np.timedelta64(1,'m')
 assert (slot[(slot>=600)&(slot<=1100)]%10==0).all()
 a=np.zeros((len(d),2))
 for k,m in enumerate([600,1100]):
  sel=(slot==m)&(td!=BAD)
  idx=d.searchsorted(td[sel])
  np.testing.assert_equal(d[idx],td[sel]);a[idx,k]=p[sel]
 return a
def code(path):
 assert len(path)==22
 z=l=b=0
 low=high=path[-1]
 for u in path[-2::-1]:
  k=int(u<low)-int(u>high);z=3*z+k+1;l+=abs(k);b+=k
  low=min(low,u);high=max(high,u)
 return z,l,b
def exact(ratios):
 u=prod(x.denominator for x in ratios)
 y=[]
 for x in ratios:
  u,r=divmod(u,x.denominator);assert r==0
  u*=x.numerator;y.append(u)
 return code(y)
def single(d,a,s):
 z=np.zeros((len(s),13),'<i8')
 ix=d.searchsorted(s);present=ix>0
 last=np.full(len(s),np.datetime64('NaT','D'));last[present]=d[ix[present]-1]
 ratios=[F(float(b))/F(float(c)) if b*c else None for c,b in a]
 for p,j in enumerate(ix):
  if j<22:continue
  mat=a[j-22:j]
  z[p,:2]=(mat>0).all(0);z[p,2]=z[p,0]*z[p,1]
  if not z[p,2] or (mat[:,1]==mat[:,0]).all():continue
  z[p,3]=1
  r=ratios[j-22:j];z[p,4:7]=exact(r);z[p,7:10]=exact(r[::-1])
  q=np.rint(1.e10*np.log(mat[:,1]/mat[:,0])).astype(np.int64)
  z[p,10:]=code(np.cumsum(q).tolist())
 return z,last
def network(d,v):
 live=v[:,:,3]>0;b=v[:,:,6]
 out=np.zeros((*b.shape,3),'<i8')
 for i in range(len(NAMES)):
  ok=(d==d[:,i,None])&live
  ok[:,i]=False
  out[:,i]=np.stack([ok.sum(1),(ok&(b>0)).sum(1),(ok&(b<0)).sum(1)],axis=1)
 return out
def panel(s,allrows):
 v,d=[np.stack(col,axis=1) for col in zip(*(single(t,a,s) for t,a in allrows))]
 g=network(d,v)
 for i in range(17):
  w=v.copy();w[:,i]=0
  np.testing.assert_equal(g[:,i],network(d,w)[:,i])
 g[v[:,:,3]==0]=0
 return np.concatenate([v,g],axis=2)
def count(z):
 first,last,complete,live,z0,l,b,zr,lr,br,zq,lq,bq,m,p,n=z.T
 ok=live>0
 flags=[first,last,complete,live,(l>0)&(l<21),z0!=zr,l!=lr,z0!=zq,b!=bq,b*bq<0,m>=9,(m>=9)&(b!=0)&(p>0)&(n>0),b>0,b<0]
 row=dict(days=len(z),**dict(zip('first last complete live interior reverse length rounded balance flip donors sides positive negative'.split(),[int(x.sum()) for x in flags[:4]]+[int(sum(x[ok])) for x in flags[4:]])))
 f=row['live']>=22
 a=f and min(row[k] for k in ['interior','reverse','length'])>=1
 allowed=a and row['sides']>=22 and min(row['positive'],row['negative'])>=1
 return row,np.array([f,a,allowed],int)
