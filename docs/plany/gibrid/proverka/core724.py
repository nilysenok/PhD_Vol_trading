from core592 import H,BAD,NAMES,np
from core687 import labels
from itertools import combinations
from scipy.sparse import csr_matrix
from functools import lru_cache
import hashlib
EPS=1.e-10
CH='SVA'
def sign(a):return (a>EPS).astype('i1')-(a< -EPS).astype('i1')
def check(a,b):np.testing.assert_allclose(a,b,atol=1.e-10,rtol=1.e-10)
@lru_cache(None)
def prep(n):
 p=np.array(list(combinations(range(n),3)))
 sys=csr_matrix((np.ones(p.size),(p.ravel(),np.arange(len(p)).repeat(3))),shape=(n,len(p)))
 return p.T,sys
def raw(a):
 (l,m,r),sys=prep(a.shape[1])
 lo=a[:,l];mid=a[:,m];hi=a[:,r]
 w=hi-lo;k=(hi-mid)-(mid-lo)
 j=np.divide(k,w,out=np.zeros_like(w),where=w>0)
 return w,k,j,mid,sys
def triple(input,remove=True):
 a=np.sort(input,axis=1)
 assert np.isfinite(a).all() and a.shape[1]==22
 w,k,j,mid,sys=raw(a)
 W,K,J=(v.mean(1) for v in (w,k,j))
 T=np.divide(K,W,out=np.zeros_like(K),where=W>0)
 V=T-J
 check(K,3*(a.mean(1)-mid.mean(1)))
 u,v=np.triu_indices(22,1)
 check(W,1.5*(a[:,v]-a[:,u]).mean(1))
 check(V*W,((j-J[:,None])*w).mean(1))
 assert (abs(j)<=1.+1.e-14).all()
 if not remove:return J,V,W
 def excluding(x):
  z=np.ascontiguousarray(x.T)
  return (z.sum(0)[None,:]-sys@z).T
 W0,K0,J0=[excluding(x) for x in (w,k,j)]
 J0/=1330
 T0=np.divide(K0,W0,out=np.zeros_like(W0),where=W0>0)
 for i,b in zip(*np.where(W0<=1.e-9*(1540*W[:,None]))):
  vals=np.delete(a[i],b)
  if vals[0]==vals[-1]:J0[i,b]=T0[i,b]=0.
  else:
   ww,kk,jj,*_=raw(vals[None,:])
   J0[i,b]=jj.mean();T0[i,b]=kk.mean()/ww.mean()
 assert np.max(abs(J0-J[:,None]),initial=0.)<=6/22+EPS
 return J,V,W,J0,T0-J0
def input_grid(ax,days,xp,h):
 assert xp.shape==(len(days),17) and (xp>0).all() and np.isfinite(xp).all()
 U=np.full(xp.shape,-1,int)
 Z=np.full_like(xp,np.nan)
 seq=[]
 for i,(ds,y) in enumerate(ax):
  seq.append(ds)
  start=np.flatnonzero(ds[:-h]>=np.datetime64('2015-01-01'))
  d=ds[start+h];u=ds[start]
  ok=np.isfinite(y[start+h]);assert np.array_equal(ok,(d!=BAD) if NAMES[i]=='IRAO' else np.ones(len(d),bool))
  start=start[ok];vv=days.searchsorted(d[ok]);uu=days.searchsorted(u[ok])
  np.testing.assert_equal(days[vv],d[ok]);np.testing.assert_equal(days[uu],u[ok])
  U[vv,i]=uu;Z[vv,i]=y[start+h]/xp[uu,i]
 assert np.all(Z[np.isfinite(Z)]>=0)
 M=np.full_like(Z,np.nan);masks=np.zeros_like(U);async_u=np.zeros_like(U,bool)
 for i in range(17):
  others=np.arange(17)!=i;ok=np.isfinite(Z)&others
  n=ok.sum(1);v=np.flatnonzero(n>=12)
  values=np.sort(np.where(ok,Z,np.inf),axis=1)
  M[v,i]=(values[v,n[v]//2]+values[v,(n[v]-1)//2])/2
  masks[:,i]=(ok*(1<<np.arange(17))).sum(1)
  assert not (masks[:,i]&(1<<i)).any()
  async_u[:,i]=np.where(ok,U,-1).max(1)>np.where(ok,U,len(days)).min(1)
 return U,Z,M,masks,async_u
def windows(ax,days,xp,h,requests):
 U,Z,M,bits,asyn=input_grid(ax,days,xp,h)
 shape=(len(requests),17,22)
 out=np.full(shape,-1,int);date=np.full(shape,np.nan)
 for i,(d,y) in enumerate(ax):
  idx=d.searchsorted(requests)[:,None]-np.arange(22,0,-1)
  ok=idx>=0
  sel=d[idx[ok]];date[:,i][ok]=sel.astype('i8');out0=np.full(len(sel),-1)
  use=sel>=np.datetime64('2015-01-01')
  out0[use]=days.searchsorted(sel[use])
  np.testing.assert_equal(days[out0[use]],sel[use])
  out[:,i][ok]=out0
 i=np.arange(17)[None,:,None]
 if not len(days):
  Z=M=np.full((1,17),np.nan);bits=np.zeros((1,17),int);U=np.full((1,17),-1);asyn=np.zeros((1,17),bool)
 p=np.where(out>=0,Z[out,i],np.nan)
 m=np.where(out>=0,M[out,i],np.nan)
 comp=np.where(out>=0,bits[out,i],0)
 u=np.where(out>=0,U[out,i],-1)
 asyncs=(asyn[out,i]&(out>=0)).any(2)
 change=(comp!=comp[:,:,:1]).any(2)
 personal=np.zeros_like(asyncs)
 for j in range(17):
  alt=(U[:,j,None]>=0)&(U>=0)&(U!=U[:,j,None])
  personal[:,j]=((out[:,j]>=0)&alt.any(1)[out[:,j]]).any(1)
 return date,u,p,m,comp,asyncs,personal,change
def compute(inputs):
 out,u,p,m,comp,asyncs,personal,change=inputs
 n=len(out)
 valid=np.isfinite(p).all(2);sync=valid&np.isfinite(m).all(2)
 V=np.zeros((n,17,3,7))
 control=np.zeros((n,17,6))
 for mode,ok in enumerate((valid,sync)):
  a,i=np.nonzero(ok)
  for j in range(0,len(a),128):
   sub=a[j:j+128],i[j:j+128]
   r=p[sub]
   def store(k,z,delz,spread,op):
    lo,hi=delz.min(1),delz.max(1)
    peak=np.maximum(hi-z,z-lo)
    stable=(sign(z)!=0)&(sign(z)==sign(lo))&(sign(z)==sign(hi))
    V[sub[0],sub[1],k,:]=np.column_stack((z,lo,hi,peak,stable,op,spread==0))
   if mode==0:
    J,v,W,removed,vremoved=triple(r)
    mean=r.mean(1);mass=r.sum(1)
    control[sub[0],sub[1],:4]=np.column_stack([mean,W,(r>1).mean(1),np.divide(r.max(1),mass,out=np.zeros(len(r)),where=mass>0)])
    store(0,J,removed,W,sign(J)*sign(mean-1)<0)
    store(1,v,vremoved,W,sign(J)*sign(v+J)<0)
   else:
    J,v,W,removed,_=triple(r-m[sub])
    control[sub[0],sub[1],4:]=np.column_stack([triple(m[sub],False)[0],W])
    store(2,J,removed,W,sign(J)*sign(V[sub[0],sub[1],0,0])<0)
 return np.stack((valid,valid,sync),axis=2),V,control
