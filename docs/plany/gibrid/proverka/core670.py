"""K673. Fixed corrections and three identified sets for linear attribution."""
import numpy as np
from math import fsum
from itertools import product

def anchors(xp,m,j):
 assert xp.shape==m.shape+(3,) and np.all(xp>0) and np.isfinite(xp).all()
 known=m>0
 f=xp[:,:,j]
 local=np.where(known,m*1e-12,f)
 a,b=[i for i in range(3) if i!=j]
 curve=np.where(known,np.sqrt(xp[:,:,a]*xp[:,:,b]),f)
 peer=f.copy()
 replace=np.zeros_like(known)
 for day in range(len(f)):
  ix=np.flatnonzero(known[day])
  if len(ix)<9:replace[day,ix]=True;continue
  ratios=f[day,ix]/local[day,ix]
  others=np.broadcast_to(ratios,(len(ix),len(ix)))[~np.eye(len(ix),dtype=bool)].reshape(len(ix),-1)
  peer[day,ix]=local[day,ix]*np.median(others,axis=1)
 ans=np.stack((local,curve,peer),axis=-1)
 assert np.all(ans>0)
 return ans,replace

def terms(f,g,T,y):
 b=f/g-1
 ok=y>0
 w=ok/(ok.sum(axis=0)*f.shape[1])
 r=np.where(ok,y/f,1)
 a=T/f[:,:,None]
 k=(w*b)[:,:,None]*(1-a)
 u=(w*b)[:,:,None]*(a-r[:,:,None])
 c=w*(b-np.log1p(b))
 d=w*(np.log1p(b)-r*b)
 assert np.all(c>=0)
 np.testing.assert_allclose(k+u-c[:,:,None],np.repeat(d[:,:,None],3,axis=2),atol=1.e-14,rtol=1.e-11)
 return np.concatenate([k,u,c[:,:,None],d[:,:,None]],axis=-1)

def aggregate(rows,idx):
 active=rows[idx]
 out=dict(zip('KS KV KA US UV UA c D'.split(),map(fsum,active.T)))
 days=np.asarray([np.bincount(np.where(idx)[0],weights=active[:,i],minlength=len(idx)) for i in range(3,6)]).T
 for mode,r in [('all',np.array([[out['US'],out['UV'],out['UA']]])),('day',days),('row',active[:,3:6])]:
  out['lo_'+mode]=fsum(r.min(axis=1))
  out['hi_'+mode]=fsum(r.max(axis=1))
 assert min(np.diff([out[k] for k in 'lo_row lo_day lo_all hi_all hi_day hi_row'.split()]))>=-1.e-11
 return out
