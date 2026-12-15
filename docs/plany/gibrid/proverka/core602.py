"""K605. Independent integer-feature and odds propagation."""
from core601 import signals,H,NAMES,gains
from math import fsum
import numpy as np
RULES=['B','XP']+[s+f+r for s in 'MJW' for f in 'BX' for r in 'REUD']

def lookup(d,y,jump):
 ok=np.isfinite(y)&(y>0)
 rv=[int(z) for z in np.rint(np.where(ok,y,0)*1e12)]
 j=[int(z) for z in np.rint(np.where(ok,jump,0)*1e12)]
 nbad=np.cumsum(np.r_[0,~ok])
 valid=np.flatnonzero(nbad[22:]==nbad[:-22])+22
 answer={}
 for k in valid:
  r,t=sum(rv[k-22:k-5]),sum(rv[k-5:k])
  if r<=0 or t<=0:continue
  answer[d[k-1]]=(17*t>5*r,r*sum(j[k-5:k])>t*sum(j[k-22:k-5]))
 return answer
def combine(db,i,e,u):
 if e not in db[i] or u not in db[i]:return 0,None
 peers=[k for k,t in enumerate(db) if i!=k and e in t and u in t]
 mask=sum(1<<j for j in peers)
 if len(peers)<12:return mask,None
 def get(day):
  T,J=db[i][day]
  m=sum(int(db[j][day][0]) for j in peers)*2>len(peers)
  return [m,J,T!=m]
 return mask,[get(u),get(e)]
def flags(axes,jumps,days):
 db=[lookup(d,y,jump) for (d,y),jump in zip(axes,jumps)]
 out=np.full((len(days),17,2,3),-1,dtype=np.int8)
 meta=np.empty((len(days),17,3),int)
 for i,(d,y) in enumerate(axes):
  idx=d.searchsorted(days)
  assert (idx>=2).all()
  for a,(e,u) in enumerate(zip(d[idx-2],d[idx-1])):
   assert e<u<days[a]
   m,x=combine(db,i,e,u)
   meta[a,i]=(int(e.astype(int)),int(u.astype(int)),m)
   if x is not None:out[a,i]=x
 return out,meta
def labels(axes,calendar,pack,X,h):
 _,F,B,_=pack
 samples=[]
 for i,(ds,y) in enumerate(axes):
  ok=(ds>=calendar[0])&(ds<=calendar[-1])
  d=ds[ok]
  s=d[:-h];v=d[h:];z=y[ok][h:]
  ix=calendar.searchsorted(s)
  use=(X[ix,i,0,0]>=0)&np.isfinite(z)
  assert (calendar[ix]==s).all() and (z[use]>=0).all()
  q=F[ix,i,H.index(h)]/B[ix,i]
  samples.append((s[use],v[use],z[use]/B[ix[use],i],q[use],X[ix[use],i,0,:]))
 return samples
def solve(p,nu,odds):
 lower=np.maximum(0.,p+nu-1.)
 upper=np.minimum(p,nu)
 if odds==1.:return p*nu
 for _ in range(64):
  t=.5*(upper+lower)
  nonpos=t*(1.-p-nu+t)<=odds*(p-t)*(nu-t)
  lower=np.where(nonpos,t,lower)
  upper=np.where(nonpos,upper,t)
 return .5*(upper+lower)
def stat(y,q,x):
 j=(y>1.).astype(int)
 a=(.5+fsum(y[j==0]))/(1+(j==0).sum())
 b=(2.+fsum(y[j==1]))/(1+j.sum())
 mat=np.bincount(j*2+x,minlength=4).reshape(2,2)
 adjusted=.5+mat
 psi=np.prod(adjusted.diagonal())/np.prod(adjusted[::-1].diagonal())
 good=len(y)>=22 and (mat.sum(0)>0).all() and (mat.sum(1)>0).all()
 den=mat.sum(0)+1
 U=a+(b-a)*adjusted[1]/den
 D=(np.bincount(x,weights=y,minlength=2)+1.)/den
 Z=(q>1.+1e-10).astype(int)
 cnt=np.bincount(2*Z+x,minlength=4).reshape(2,2)
 assert a<1.<b
 return a,b,psi,mat,cnt,good,U,D
def action(B,F,X,smry):
 a,b,psi,mat,cnt,good,U,D=smry
 out=np.repeat(F[:,None],4,axis=1)
 q=F/B
 rows=cnt[(q>1.+1e-10).astype(int)]
 nu=(rows[:,1]+1.)/(rows.sum(1)+2)
 status=np.select([X[:,0]<0,np.full(len(B),not good),(rows==0).any(1),(q<=a+1e-10)|(q>=b-1e-10)],[1,2,3,4],0)
 idx=status==0
 p=(q[idx]-a)/(b-a)
 z=nu[idx]
 t=solve(p,z,psi)
 c=np.stack([(p-t)/(1.-z),t/z],axis=1)
 assert np.all((c>=-1e-12)&(c<=1+1e-12))
 f=B[idx,None]*(a+(b-a)*c)
 np.testing.assert_allclose(f[:,0]*(1-z)+f[:,1]*z,F[idx],rtol=1.e-12,atol=1e-15)
 if psi!=1.:out[idx,:2]=np.take_along_axis(f,X[idx],axis=1)
 out[idx,2]=B[idx]*U[X[idx,0]]
 out[idx,3]=B[idx]*D[X[idx,0]]
 assert np.isfinite(out).all() and (out>0).all()
 return out,status
def decompose(y,F):
 v=y>0
 k=1./(17*v.sum(0))
 B,X=F[:,:,:2].transpose(2,0,1)
 for j,label in enumerate('MJW'):
  mb=F[:,:,2+j*8]/B;mx=F[:,:,6+j*8]/X
  offset=y*(1/X-1/B)*(1-1/mb)
  react=(y/X)*(1/mb-1/mx)+np.log(mb/mx)
  yield label,fsum((offset*k)[v]),fsum((react*k)[v])
