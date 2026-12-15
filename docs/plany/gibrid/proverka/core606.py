"""K609. Exact grouping of two binary labels and thresholded normalized actions."""
from core605 import signals,flags,NAMES,H,gains,codes,midpoint,outcomes,feature
from fractions import Fraction
from math import fsum,sqrt
import numpy as np
RULES=['B','XP']+[s+r for s in 'FRL' for r in 'RANCGZE']
VAR=['A','N','C','G','B0','B1']
def margins(h,d,groups):
 if not len(h):return [Fraction(0)]*4
 _,idx=np.unique(groups,return_inverse=True)
 n=np.bincount(idx);H=np.bincount(idx[h==1],minlength=len(n));D=np.bincount(idx[d==1],minlength=len(n))
 exact=sum((Fraction(int(u)*int(v),int(total)) for u,v,total in zip(H,D,n)),Fraction())
 lower=int(np.maximum(0,H+D-n).sum());upper=int(np.minimum(H,D).sum())
 cross=int(np.dot(h.astype(np.int64),d.astype(np.int64)))
 assert lower<=exact<=upper and lower<=cross<=upper
 return cross,exact,lower,upper
def cells(month,h,d):
 actual,expected,lo,hi=margins(h,d,month//3)
 C=margins(h,d,month)[1]
 G=Fraction(int(h.sum())*int(d.sum()),max(len(h),1))
 marks=[actual,expected,C,G,lo,hi]
 H,D,N=int(h.sum()),int(d.sum()),len(h)
 matrix=np.array([[N-H-D+c,D-c,H-c,c] for c in marks],float).reshape(-1,2,2)
 assert matrix.min()>=0 and np.max(abs(matrix.sum((1,2))-N))<=1.e-12
 assert np.max(abs(matrix[:,1,:].sum(1)-H))<1.e-12 and np.max(abs(matrix[:,:,1].sum(1)-D))<1.e-12
 return matrix
def estimate(z,x,mid,final,sig,dates):
 good=mid>=0
 y=z[good];x=x[good];h=mid[good];d=final[good]
 assert np.array_equal(y>1.,d==1)
 month=dates[good].astype('datetime64[M]').astype(int)
 n=len(y);mass=sqrt(max(1,n))
 counts=np.stack([cells(month[x==j],h[x==j],d[x==j]) for j in (0,1)],axis=1)
 nx=np.bincount(x.astype(int),minlength=2)
 center=(counts.sum(axis=1)+.5)/(n+2.)
 sub=(counts+mass*center[:,None,:,:])/(mass+nx)[None,:,None,None]
 def tr(a):
  denom=a.sum(axis=-1)
  return denom[...,1],a[...,1,1]/denom[...,1],a[...,0,1]/denom[...,0]
 q,r,l=tr(center);qx,rx,lx=tr(sub)
 full=qx*rx+(1.-qx)*lx
 direct=np.array([((d[x==j]==1).sum()+mass*(d.sum()+1)/(n+2))/(nx[j]+mass) for j in (0,1)])
 assert np.max(abs(full-direct))<=1.e-12
 bq,br,bl=q[:,None],r[:,None],l[:,None]
 if sig=='F':prob=qx*br+(1.-qx)*bl
 if sig=='R':prob=bq*rx+(1.-bq)*bl
 if sig=='L':prob=bq*br+(1.-bq)*lx
 a=(fsum(y[d==0])+.5)/(1+(d==0).sum());b=(fsum(y[d==1])+2.)/(1+d.sum())
 raw=a+(b-a)*prob
 phi=np.log(raw[:,1]/raw[:,0])
 ready=bool(n>=22 and nx.min()>0 and 0<h.sum()<n and 0<d.sum()<n)
 factor=np.stack((raw[0]/raw[1],raw[0],raw[1],raw[0]/raw[2],raw[0]/raw[3],raw[1]/raw[0]),axis=1)
 weights=(nx+1.)/(n+2.)
 norm=(factor*weights[:,None]).sum(0)
 factor/=np.where(factor[0]==factor[1],factor[0],norm)
 assert np.isfinite(factor).all() and (factor>0.).all() and np.max(abs((factor*weights[:,None]).sum(0)-1.))<1.e-13
 if not ready:factor[:]=1.
 stats=dict(n=n,nh=h.sum(),nd=d.sum(),ready=ready,a=a,b=b)
 entries=[]
 for j in (0,1):
  for m,v in enumerate(VAR):
   entries.append(dict(mode=v,x=j,nx=nx[j],q=q[m],r=r[m],l=l[m],qx=qx[m,j],rx=rx[m,j],lx=lx[m,j],prob=prob[m,j],direct=direct[j],full=full[m,j],level=raw[m,j],phi=phi[m],
   **dict(zip(['n00','n01','n10','n11'],counts[m,j].ravel()))))
 return stats,entries,factor
def issue(xp,K,sig,model):
 x=feature(K,sig)
 ok=(x[:,0]>=0)&model[0]['ready']
 f=np.tile(xp[:,None],(1,7))
 f[ok,:6]*=model[-1][x[ok,0]]
 f[ok,6]*=model[-1][x[ok,1],0]
 return f,ok
