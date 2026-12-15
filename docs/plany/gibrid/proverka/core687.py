"""K690. Support by personal positions, separate labelled stage."""
import numpy as np
from core592 import BAD,H,NAMES
from itertools import combinations
CH='SVAK'
LAM=np.array([[0,17/16,0,17/16],[0,0,1.5,1.5],[0,17/16,1.5,31/32],[0,51/50,51/50,51/50]])
def eq(x,y):
 assert np.isfinite(x).all() and np.isfinite(y).all()
 np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9)
def graphs():
 i,h=np.indices((17,3)).reshape(2,-1)
 I=i[:,None]!=i;J=h[:,None]!=h
 neigh=np.stack([I&~J,~I&J,I&J,I|J])
 deg=np.array([16,2,32,50])
 assert (neigh.sum(2)==deg[:,None]).all()
 p=neigh/deg[:,None,None]
 eq(p,p.transpose(0,2,1));eq(p.sum(-1),np.ones((4,51)))
 assert not np.diagonal(p,axis1=1,axis2=2).any()
 L=np.eye(51)-p
 eq(L[3],(16*L[0]+2*L[1]+32*L[2])/50)
 eq(L[3],51/50*(np.eye(51)-1/51))
 eq(L[2],L[0]+L[1]-np.einsum('ij,jk->ik',L[0],L[1]))
 return L
def labels(days,cal,edge):
 use=days[days<edge]
 out=np.full((len(use),17,3),np.datetime64('NaT','D'))
 for i,axis in enumerate(cal):
  d=axis[axis<edge]
  assert (np.diff(d)>np.timedelta64(0,'D')).all()
  for k,h in enumerate(H):
   ix=np.flatnonzero(np.isin(d[:-h],use))
   v=d[ix+h]
   ok=(v!=BAD) if NAMES[i]=='IRAO' else np.ones(len(ix),bool)
   out[use.searchsorted(d[ix[ok]]),i,k]=v[ok]
 return out
def inputs(xp,t):
 assert xp.shape==t.shape and xp.shape[1:]==(17,3)
 assert np.isfinite(xp).all() and (xp>0).all() and np.isfinite(t).all() and (t>0).all()
 x=np.tanh(np.log(t/xp));z=x-x.mean(1,keepdims=True)
 u=np.tanh(np.log(xp[:,:,2]/xp[:,:,0]))
 return np.stack([np.ones_like(x),x,z,np.broadcast_to(u[:,:,None],x.shape)],-1)
def support(days,cal,cut,w):
 v=labels(days,cal,cut);s=days[:len(v)];good=~np.isnat(v)
 assert np.all((v<cut)[good]) and np.all((v>s[:,None,None])[good])
 complete=good.all((1,2))
 m=v[complete];f=s[complete];n=len(f)
 mixed=(m!=m[:,:1,:]).any((1,2)).sum()
 W=w[:len(v)][complete]
 spans=np.ptp(W[:,:,:,1:],axis=0).min((0,1)) if n else np.zeros(3)
 return dict(issued=len(s),**{'h'+str(h):k for h,k in zip(H,good.sum((0,1)))},complete=n,first=str(f[0]) if n else '',last=str(f[-1]) if n else '',mixed=mixed,minx=spans[0],minz=spans[1],minu=spans[2],active=n>=22 and min(spans)>1.e-12),v,complete
def outcomes(axes,v,prices):
 assert v.shape==prices.shape and not np.isnat(v).any()
 r=np.empty_like(prices)
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(v[:,i])
  assert np.array_equal(ds[idx],v[:,i])
  r[:,i]=y[idx]/prices[:,i]
 assert np.isfinite(r).all() and (r>=0).all()
 return r
def cosine(x,y):
 a=np.linalg.norm(x);b=np.linalg.norm(y)
 if min(a,b)<=1.e-12:return np.nan
 return (x*y).sum()/a/b
def decompose(r):
 mean=r.mean((1,2),keepdims=True)
 m=r.mean(2,keepdims=True)-mean
 h=r.mean(1,keepdims=True)-mean
 z=r-mean-m-h
 components=np.stack(np.broadcast_arrays(mean,m,h,z),1).reshape(len(r),4,51)
 for i,j in combinations(range(4),2):
  eq((components[:,i]*components[:,j]).mean(1),np.zeros(len(r)))
 return components
def geometry(r,w):
 assert w.shape==r.shape+(4,) and len(r)
 L=graphs()
 d=decompose(r);M=r.reshape(-1,51);Z=w.reshape(-1,51,4)
 y=np.einsum('kij,tj->kti',L,M)
 f=np.einsum('kij,tjd->ktid',L,Z)
 eq(f[0,:,:,1],f[0,:,:,2]);eq(f[1,:,:,3],np.zeros_like(M))
 eq(np.einsum('kc,tci->kti',LAM,d),y)
 for n,p in enumerate(L):
  degree=[16,2,32,50][n]
  ref=np.stack([(M[:,i,None]-M[:,row<0]).sum(1)/degree for i,row in enumerate(p)],1)
  eq(y[n],ref)
 energy=(y*y).mean((1,2))
 parts=LAM**2*(d*d).mean((0,2))
 eq(parts.sum(1),energy)
 g=(y[:,:,:,None]*Z).mean(1)
 eq(g[3],(16*g[0]+2*g[1]+32*g[2])/50)
 result=[]
 for k,ch in enumerate(CH):
  sums=(y[k]*y[k]).sum(1)
  peak=sums.max()/sums.sum() if np.linalg.norm(y[k])>1.e-12 else np.nan
  result.append(dict(channel=ch,energy=energy[k],name=parts[k,1],term=parts[k,2],resid=parts[k,3],peak=peak,
     **dict(zip(['one','x','z','u'],(f[k]*f[k]).mean((0,1)))),norm=np.linalg.norm(g[k]),
     **{'cos'+other:cosine(g[k],g[j]) for j,other in enumerate(CH)}))
 return result,g.reshape(4,17,3,4)
