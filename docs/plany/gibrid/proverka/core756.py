from core592 import axis,NAMES,np
from decimal import Decimal as Q,getcontext
import hashlib
getcontext().prec=66
signals='RDB'
def digest(m):return hashlib.sha256(m.tobytes(order='C')).hexdigest()
def scaled(q):return [None if np.isnan(v) else int(np.rint(v*1.e12)) for v in q]
def known(ax,s):
 z=np.full((len(s),len(ax),3),-1,dtype='<i8')
 for i,(ds,y) in enumerate(ax):
  u=scaled(y[:ds.searchsorted(s[-1],side='right')])
  for j,r in enumerate(ds.searchsorted(s)):
   if r<22 or r>=len(u) or ds[r]!=s[j]:continue
   v=u[r-22:r+1]
   if None in v:continue
   total=sum(v[:-1])
   if total>0:z[j,i,:2]=total,v[-1]
 ok=z[:,:,0]>0
 z[:,:,2]=np.where(ok,ok.sum(1)[:,None]-1,-1)
 return z
def mark(a):
 x=a[:,:,0];w=22*a[:,:,1]
 up=(x>0)&(w>x)
 return np.stack((up,(x>0)&(w<x),up.sum(1)[:,None]>up),axis=2)
def response(q):
 return [11*(2*q[j]-q[j-1]-q[j+1]) for j in (18,23,28)]
def settled(ax,s,z):
 out=np.zeros((*z.shape[:2],4),'<i8')
 no=z[:,:,0]<0;narrow=(~no)&(z[:,:,2]<8)
 broken=young=0
 for i,(ds,y) in enumerate(ax):
  u=scaled(y[:ds.searchsorted(s[-1],side='right')])
  for j in np.flatnonzero(z[:,i,2]>=8):
   r=ds.searchsorted(s[j])
   if r+29>=len(u):young+=1;continue
   seq=u[r:r+30]
   if None in seq:broken+=1;continue
   out[j,i]=[*response(seq),1]
 assert out[:,:,3].sum()+young+broken+no.sum()+narrow.sum()==no.size
 return out,dict(history=no.sum(),narrow=narrow.sum(),young=young,broken=broken)
def transform(q):
 ok=np.flatnonzero(q[:,0]>0)
 r={i:1-(Q(22*int(q[i,0]))/int(21*q[i,0]+22*q[i,1])).sqrt() for i in ok}
 pos={i:max(x,Q(0)) for i,x in r.items()}
 return {i:(pos[i],max(-r[i],Q(0)),sum(pos[l] for l in ok if l!=i)/int(q[i,2])) for i in ok if q[i,2]>=8}
