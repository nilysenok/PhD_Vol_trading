"""K681. Recipient-specific donor parity on 17-slot segments."""
from core650 import *
from core656 import top
def shift(valid):
 slots=np.arange(17)
 after=np.minimum.accumulate(np.where(valid,slots,17)[...,::-1],axis=-1)[...,::-1]
 nxt=np.roll(after,-1,axis=-1)
 return np.where(nxt==17,after[...,:1],nxt).clip(max=16)
def chunk(R):
 n=len(R);seen=np.isfinite(R);peaks,nz=top(R)
 ids=np.stack([np.delete(np.arange(17),i) for i in range(17)])
 signs=np.sign(np.where(peaks,R,0)).astype(int)
 def side(ix):
  enough=seen[:,ix].sum(2)>=4
  b=peaks[:,ix].sum(2)>=2
  t=b*np.sign(signs[:,ix].sum(2))
  return enough,b,t
 left,B,T=side(ids[:,::2]);right,D,U=side(ids[:,1::2])
 available=left&right&seen
 use=available.reshape(n,17,3,17).copy()
 use&=(use.sum(-1)>=2)[...,None]
 m=use.sum(-1);total=m.sum(-1);den=np.maximum(total,1)
 nxt=shift(use)
 def part(z):return z.reshape(n,17,3,17)*use
 X=np.zeros((n,17,19))
 for k,(a,b) in enumerate([(B,D),(T,U),(peaks,B&D)]):
  x=part(a);y=part(b)
  p=(x*y).sum((-2,-1));p1=(x*np.take_along_axis(y,nxt,axis=-1)).sum((-2,-1))
  sx=x.sum(-1);sy=y.sum(-1)
  q=(sx*sy/np.maximum(m,1)).sum(-1)
  u=sx.sum(-1);v=sy.sum(-1)
  X[:,:,6*k:6*k+6]=np.stack([p-q,p1-q,p,p-u*v/den,q,(u+v)/2],axis=2)/den[...,None]
  assert (abs(X[:,:,6*k]+X[:,:,6*k+4]-X[:,:,6*k+2])<=1.e-12).all()
 X[:,:,18]=total>0
 cols=[seen.sum(-1),nz,peaks.sum(-1),available.sum(-1),total,(m>0).sum(-1)]
 return X,np.stack(cols+[part(t).sum((-2,-1)) for t in (B,D,B&D,peaks&B&D)],axis=-1)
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
