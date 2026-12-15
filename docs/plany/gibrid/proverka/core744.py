from core592 import NAMES,H,np
from functools import lru_cache
marks='GMF';rules='AEWUH'
def weekday(d):return (d+3)%7
def month(d):return np.asarray(d).astype('datetime64[D]').astype('datetime64[M]').astype(int)
def number(d):return d-month(d).astype('datetime64[M]').astype('datetime64[D]').astype(int)+1
def fest(d):
 m=(month(d)%12+1)*100+number(d)
 return (m<=108)|np.isin(m,[223,308,501,509,612,1104])
def marker(a,b):
 return (b-a>=3,month(a)!=month(b),(weekday(b)==4)&(number(b)<=7))
def tags(a,q,v):
 return np.stack([2*x+y for x,y in zip(marker(a,q),marker(q,v))],-1)
def earlier(t,s):
 i=t.searchsorted(s)
 if not len(t):return s-1
 return np.where(i,t[i-1],s-1)
def Apath(s,d,h):
 choices=s[:,None]+np.arange(1,111)
 mask=(weekday(choices)<5)&~fest(choices)
 assert mask.sum(1).min()>=h
 z=np.sort(np.where(mask,choices,10**8),axis=1)
 path=np.column_stack([d,s,z])
 return tags(*path[:,h-1:h+2].T)
def empirical(t,s,d,h,A):
 n=len(t)-h
 if n<1:return A
 r=t[:n]
 a=d[:,None] if h==1 else s[:,None]+(t[h-2:-2]-r)
 q=s[:,None]+(t[h-1:-1]-r)
 v=s[:,None]+(t[h:]-r)
 seen=weekday(s[:,None])==weekday(r)
 u=tags(a,q,v)
 out=np.empty_like(A)
 for k in range(4):
  flag=u==k
  out[:,:,k]=(flag.mean(1)+(flag&seen[:,:,None]).sum(1))/(seen.sum(1)[:,None]+1)
 return out
def weight(train,cut):
 union=np.unique(np.concatenate(train))
 if not len(union):raise ValueError('empty training history')
 grid=np.arange(union.min(),cut)
 rates=[]
 for special in (False,True):
  g=weekday(grid)+7*special*fest(grid)
  rates.append((np.bincount(g[np.isin(grid,union)],minlength=14)+.5)/(np.bincount(g,minlength=14)+1))
 k=np.array(list(map(len,train)))
 return rates,(k+22*k.mean()/len(union))/(len(union)+22)
def kernel(p):
 n,t=p.shape
 K=np.zeros((n,t+1,t+1))
 for i in range(t):
  K[:,i,i+1]=p[:,i]
  K[:,i,i+2:]=p[:,i+1:]*np.cumprod(1-p[:,i:-1],axis=1)
 return K
def forecast(s,d,p,A,horizons):
 K=kernel(p);n,m=K.shape[:2]
 u=s[:,None]+np.arange(m)
 R=np.zeros((n,m));R[:,0]=1.
 out={}
 for j in range(max(horizons)+1):
  if j+2 in horizons or j==0 and 1 in horizons:
   mm=marker(u[:,:,None],u[:,None,:])
   for h in ([1,2] if j==0 else [j+2]):
    if h not in horizons:continue
    scores=np.zeros((n,3,4))
    for k,f in enumerate(mm):
     if h==1:
      old=marker(d,s)[k]
      L=np.stack([R*(~old)[:,None],R*old[:,None]],axis=-1)
     else:
      L=np.stack([np.einsum('ni,nij->nj',R,K*t) for t in (~f,f)],axis=-1)
     B=np.stack([(K*t).sum(2) for t in (~f,f)],axis=-1)
     scores[:,k]=np.einsum('nia,nib->nab',L,B).reshape(n,4)
    out[h]=scores
  R=np.einsum('ni,nij->nj',R,K)
  if j+1 in horizons:
   tail=np.maximum(0.,1.-R.sum(1))
   out[j+1]=(out[j+1]+tail[:,None,None]*A[j+1],tail)
 return out
def law(cal,s,cut,horizons=H):
 train=[a[a<cut] for a in cal]
 (rw,rh),fraction=weight(train,cut)
 grid=s[:,None]+np.arange(1,67)
 idx=weekday(grid)
 ls=rw[idx],rh[idx+7*fest(grid)]
 bank={h:np.empty((len(s),len(cal),3,5,4)) for h in horizons}
 unused={h:np.zeros((len(s),len(cal),5)) for h in horizons}
 memo={}
 for i,(ds,tr) in enumerate(zip(cal,train)):
  d=earlier(ds,s)
  A={h:np.eye(4)[Apath(s,d,h)] for h in horizons}
  for h in horizons:
   bank[h][:,i,:,0]=A[h]
   bank[h][:,i,:,1]=empirical(tr,s,d,h,A[h])
  for k,key in enumerate([(0,fraction[i]),(1,1.),(1,fraction[i])],2):
   sig=key+(d.tobytes(),)
   if sig not in memo:memo[sig]=forecast(s,d,ls[key[0]]*key[1],A,horizons)
   for h,(p,t) in memo[sig].items():
    bank[h][:,i,:,k]=p;unused[h][:,i,k]=t
 for h,P in bank.items():
  np.testing.assert_allclose(P.sum(-1),1.,atol=1.e-12,rtol=0.)
  assert P.min()>=0 and P.max()<=1+1.e-12
  if h>=5:
   for j in range(7):
    part=P[weekday(s)==j,:,0,1]
    if len(part):assert (part==part[0]).all()
 return bank,unused
def calendar(cal,s,cut,h):
 before=[];rows=[]
 for i,ds in enumerate(cal):
  before.append(max(0,int(ds.searchsorted(cut))-h))
  idx=np.flatnonzero((ds>=s[0])&(ds<=s[-1]))[:-h]
  idx=idx[idx+h>=2]
  rows.extend((s.searchsorted(ds[j]),i,ds[j+h-2],ds[j+h-1],ds[j+h]) for j in idx)
 train=min(before)
 a=np.array(rows,int).reshape(-1,5)
 personal=np.bincount(a[:,1],minlength=len(cal)).min()
 return dict(train=train,personal=personal,n=len(rows),active=int(train>=22 and personal>=1)),a
