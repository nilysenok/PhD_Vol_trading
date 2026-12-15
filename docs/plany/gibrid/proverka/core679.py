"""K682. Independent batched projections on prior and current slots."""
from core650 import *
def market(raw):
 r=1.e4*raw
 ids=np.stack([np.delete(np.arange(17),i) for i in range(17)])
 ok=np.isfinite(r)
 y=np.where(ok,r,0.)
 def group(ix):
  n=ok[:,ix].sum(2)
  return y[:,ix].sum(2)/np.maximum(n,1),n>=4
 l,left=group(ids[:,::2]);k,right=group(ids[:,1::2])
 valid=left&right&ok
 valid&=valid.sum(-1,keepdims=True)>=2
 return valid,y,(l+k)*.5,l*k>0
def center(x,w):
 n=np.maximum(1,w.sum(1,keepdims=True))
 m=(x*w).sum(1,keepdims=True)/n
 z=(x-m)*w
 return m,z,(z*z).sum(1,keepdims=True)/n
def orth(v,w):
 assert (abs(v.sum(1))<=1e-9*(w.sum(1)+abs(v).sum(1))).all()
def estimate(valid,rv,factor,co):
 n=len(rv)
 X=np.zeros((n,19));Z=np.zeros((n,15))
 mask=valid[:,:-1].reshape(n,-1)
 last=valid[:,-1]
 Z[:,0]=valid[:,:-1].any(-1).sum(1)
 Z[:,1]=mask.sum(1);Z[:,2]=last.sum(1)
 u=factor[:,:-1].reshape(n,-1);q=rv[:,:-1].reshape(n,-1)
 uf,df,vf=center(u,mask);uq,dq,vq=center(q,mask)
 v1=center(u[:,:561],mask[:,:561])[2];v2=center(u[:,561:],mask[:,561:])[2]
 vd=center(factor[:,-1],last)[2]
 good=np.minimum.reduce([vf,vq,v1,v2,vd])[:,0]>1.e-12
 if not good.any():return X,Z
 w=mask[good];t=last[good];j=co[good,:-1].reshape(len(w),-1)
 x=df[good]/np.sqrt(vf[good]);y=dq[good]/np.sqrt(vq[good])
 D=(factor[good,-1]-uf[good])/np.sqrt(vf[good])*t
 Y=(rv[good,-1]-uq[good])/np.sqrt(vq[good])*t
 def avg(z):return z.sum(1,keepdims=True)/w.sum(1,keepdims=True)
 def cur(z):return z.sum(1,keepdims=True)/t.sum(1,keepdims=True)
 beta=avg(x*y);Z[good,3]=beta[:,0]
 for i,sl in enumerate((slice(None,561),slice(561,None))):
  dx=center(x[:,sl],w[:,sl])[1];dy=center(y[:,sl],w[:,sl])[1]
  Z[good,4+i]=(dx*dy).sum(1)/(dx*dx).sum(1)
 e=Y-beta*D
 pos=np.where(t,np.arange(51),51)
 cum=np.minimum.accumulate(pos[:,::-1],axis=1)[:,::-1]
 nxt=np.roll(cum,-1,axis=1);nxt=np.where(nxt==51,cum[:,0,None],nxt)
 el=np.take_along_axis(e,nxt,axis=1)*t
 E=cur(e*D);C=cur(e*e)
 dx=(D-cur(D))*t
 for h,(g,G) in enumerate(((x*abs(x),D*abs(D)),(abs(x),abs(D)),(x*j,D*co[good,-1]))):
  a=avg(g);b=avg(g*x)
  z=(g-a-x*b)*w
  orth(z,w);orth(z*x,w)
  zz=(G-a-D*b)*t
  dg=(G-cur(G))*t
  resid=dg-dx*(cur(dx*dg)/cur(dx*dx))
  orth(resid,t);orth(resid*D,t)
  p=zz*e;R=cur(p);U=cur(e*G)
  assert (abs(R-U+a*cur(e)+b*E)<=1e-9*(1+cur(abs(p)+abs(e*G)+abs(a*e)+abs(b*e*D)))).all()
  delta=(abs(p-R)*t).max(1,keepdims=True)/(t.sum(1,keepdims=True)-1)
  X[good,6*h:6*h+6]=np.hstack((R,cur(el*zz),E,cur(e*resid),U,C))
  Z[good,6+3*h:9+3*h]=np.hstack((cur(zz),cur(D*zz),delta))
 X[good,18]=1
 assert np.isfinite(X).all() and np.isfinite(Z).all()
 return X,Z
def query(days,panel):
 ds,raw=panel;ids=ds.searchsorted(days)-1
 X=np.zeros((len(days),17,19));Z=np.zeros((len(days),17,15))
 L=max(0,ids.min()-22);R=ids.max()+1
 src=market(raw[L:R])
 js=np.flatnonzero(ids>=22)
 for u in range(0,len(js),16):
  rows=js[u:u+16];idx=ids[rows,None]-L+np.arange(-22,1)
  def pack(t):return np.ascontiguousarray(t[idx].transpose(0,2,1,3)).reshape(-1,23,51)
  x,z=estimate(*(pack(t) for t in src))
  X[rows]=x.reshape(-1,17,19);Z[rows]=z.reshape(-1,17,15)
 return X,np.where(ids>=0,ds[ids],np.datetime64('NaT')),Z
def check(days,panel):
 ds,raw=panel;before=raw.copy()
 out=query(days,panel)
 for k in (1,len(days)):
  j=ds<days[k-1]
  part=query(days[:k],(ds[j].copy(),raw[j].copy()))
  for a,b in zip(out,part):np.testing.assert_equal(a[:k],b)
 np.testing.assert_equal(before,raw)
 return out
