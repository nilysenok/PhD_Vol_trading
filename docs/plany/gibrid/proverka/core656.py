"""K659. Conditional coincidence on pair-specific slot supports."""
from core650 import *
def top(R):
 seen=np.isfinite(R)
 mag=np.where(seen,abs(R),0)
 count=(mag>0).sum(-1)
 order=np.argsort(-mag,axis=-1,kind='stable')
 h=np.zeros(R.shape,bool)
 np.put_along_axis(h,order,np.arange(51)<((count+3)//4)[...,None],axis=-1)
 assert not (h&(mag==0)).any()
 return h,count
def shift(valid):
 index=np.where(valid,np.arange(16),16)
 fromhere=np.minimum.accumulate(index[...,::-1],axis=-1)[...,::-1]
 nxt=np.roll(fromhere,-1,axis=-1)
 return np.where(nxt==16,fromhere[...,:1],nxt).clip(max=15)
def chunk(R):
 n=len(R);seen=np.isfinite(R);H0,nz=top(R)
 triple=lambda a:a.reshape(n,17,3,17)
 a=triple(seen);valid=a[...,:-1]&a[...,1:]
 valid=valid[:,:,None]&valid[:,None,:]&(~np.eye(17,dtype=bool))[None,:,:,None,None]
 use=valid.sum(-1)>=2
 valid&=use[...,None]
 m=valid.sum(-1);tot=m.sum(-1);pairs=tot.sum(-1)
 partner=(tot>0).sum(-1)
 nxt=shift(valid)
 sign=triple(np.sign(np.where(seen,R,0)).astype(np.int32))
 S=triple(H0).astype(np.int32)[...,:-1];V=S*sign[...,:-1]
 A=S*(sign[...,:-1]*sign[...,1:]<0)
 X=np.zeros((n,17,19))
 for k,(a,b) in enumerate([(S,S),(V,V),(A,S)]):
  i=a[:,:,None]*valid;j=b[:,None]*valid
  sj=np.take_along_axis(j,nxt,axis=-1)
  ni=i.sum(-1);nj=j.sum(-1)
  P=np.sum(i*j,axis=-1);PL=np.sum(i*sj,axis=-1)
  Q=ni*nj/np.maximum(1,m)
  QG=ni.sum(-1)*nj.sum(-1)/np.maximum(1,tot)
  if k!=2:
   np.testing.assert_array_equal(P,P.swapaxes(1,2))
   np.testing.assert_array_equal(Q,Q.swapaxes(1,2))
  for pos,u in enumerate([(P-Q).sum(-1),(PL-Q).sum(-1),P.sum(-1),P.sum(-1)-QG,Q.sum(-1),ni.sum(-1)]):
   X[:,:,k*6+pos]=u.sum(-1)/np.maximum(1,pairs)
  assert abs(X[:,:,k*6]+X[:,:,k*6+4]-X[:,:,k*6+2]).max()<1.e-12
 X[:,:,18]=partner>=8
 X[partner<8]=0.
 return X,np.stack([seen.sum(-1),nz,H0.sum(-1),partner,pairs,use.sum((-2,-1))],axis=2)
def query(days,panel):
 ds,raw=panel
 ids=ds.searchsorted(days)-1
 side=ids>=0
 R=raw[np.maximum(ids,0)].copy()
 R[~side]=np.nan
 F,info=[np.concatenate(t) for t in zip(*(chunk(R[k:k+16]) for k in range(0,len(R),16)))]
 return F,np.where(side,ds[ids],np.datetime64('NaT')),info
def check(days,panel):
 ds,raw=panel
 a=query(days,panel)
 for n in (1,len(days)):
  j=ds<days[n-1]
  out=query(days[:n],(ds[j].copy(),raw[j].copy()))
  for x,y in zip(a,out):np.testing.assert_array_equal(x[:n],y)
 return a
