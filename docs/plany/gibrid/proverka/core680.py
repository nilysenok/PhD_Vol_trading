"""K683. Bounded signed responses on two disjoint time windows."""
from core650 import *
from core679 import market,center
def energy(p,u):
 d=1+p*p+u*u
 s=p*p-u*u
 return d,(s,-s,-2*p*u)
def responses(x,u,t,beta,b1,b2):
 p=x*beta
 m=t.sum(1)
 assert (m>=2).all() and not p[~t].any() and not u[~t].any()
 def avg(w):return w.sum(1)/m
 def positive(v):return np.maximum(v,0.)
 d,n=energy(p,u)
 nxt=np.minimum.accumulate(np.where(t,np.arange(51),51)[:,::-1],axis=1)[:,::-1]
 dest=np.roll(nxt,-1,axis=1)
 ul=np.take_along_axis(u,np.where(dest==51,nxt[:,0,None],dest),axis=1)*t
 dl,nl=energy(p,ul)
 d1,n1=energy(x*b1,u)
 d2,n2=energy(x*b2,u)
 c=avg((u-p)**2/d)
 ret=np.empty((len(x),18));aux=np.empty((len(x),9))
 for j in range(3):
  w=positive(n[j])/d;r=avg(w)
  l=avg(positive(nl[j])/dl)
  e=avg(n[j if j==2 else 0]/d)
  g=positive(n[j]).sum(1)/(t*d).sum(1)
  large=avg(positive(n[j]))
  delta=(abs(w-r[:,None])*t).max(1)/(m-1)
  assert (delta<=1/m+1.e-12).all()
  for a in [r,l,g]:assert ((a>=-1.e-12)&(a<=1.+1.e-12)).all()
  assert (large>=0).all() and ((c>=0)&(c<=2.+1.e-12)).all()
  ret[:,6*j:6*j+6]=np.column_stack([r,l,e,g,large,c])
  aux[:,3*j:3*j+3]=np.column_stack([avg(positive(n1[j])/d1),avg(positive(n2[j])/d2),delta])
 assert (abs(ret[:,0]-ret[:,6]-ret[:,2])<=1.e-12).all()
 return ret,aux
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
 w=mask[good];t=last[good]
 x=df[good]/np.sqrt(vf[good]);y=dq[good]/np.sqrt(vq[good])
 D=(factor[good,-1]-uf[good])/np.sqrt(vf[good])*t
 Y=(rv[good,-1]-uq[good])/np.sqrt(vq[good])*t
 def avg(z):return z.sum(1,keepdims=True)/w.sum(1,keepdims=True)
 def cur(z):return z.sum(1,keepdims=True)/t.sum(1,keepdims=True)
 beta=avg(x*y);Z[good,3]=beta[:,0]
 for i,sl in enumerate((slice(None,561),slice(561,None))):
  dx=center(x[:,sl],w[:,sl])[1];dy=center(y[:,sl],w[:,sl])[1]
  Z[good,4+i]=(dx*dy).sum(1)/(dx*dx).sum(1)
 X[good,:18],Z[good,6:]=responses(D,Y,t,beta,Z[good,4:5],Z[good,5:6])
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
