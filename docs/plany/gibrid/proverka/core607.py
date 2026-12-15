"""K610. Independent matched paths and directional coupling estimates."""
from core605 import signals,flags,NAMES,H,gains,codes,midpoint,outcomes,feature as signal605
from math import fsum,sqrt
import numpy as np
RULES=['B','XP']+[s+r for s in 'IMB' for r in 'RAPQCDZE']
VAR='APQCV'
def feature(k,sig):return signal605(k,{'I':'F','M':'R','B':'L'}[sig])
def aligned(data):
 groups={}
 for i,(s,v,z,k,w,y,f,a,b) in enumerate(data):
  for key,m,d in zip(zip(s,w,v),a,b):
   if m<0:continue
   g=groups.setdefault(key,{})
   assert i not in g
   g[i]=(int(m),int(d))
 out=[]
 for i,rec in enumerate(data):
  s,v,z,k,w,y,f,a,b=rec
  links=np.zeros((len(a),5),dtype=int)
  for n,key in enumerate(zip(s,w,v)):
   if a[n]<0:continue
   g=groups[key]
   rest=[(j,h,d) for j,(h,d) in g.items() if j!=i]
   mask=sum(1<<j for j,h,d in rest)
   m,dh,dd,hd=len(rest),sum(h for j,h,d in rest),sum(d for j,h,d in rest),sum(h*d for j,h,d in rest)
   assert mask&(1<<i)==0
   assert int(m*a[n]*b[n]-dh*b[n]-dd*a[n]+hd)==sum((a[n]-h)*(b[n]-d) for j,h,d in rest)
   links[n]=mask,m,dh,dd,hd
  out.append((*rec,links))
 return out
def distributions(a,b,peers):
 n=len(a)
 v=peers[:,1]
 assert (v>=12).all()
 own=np.zeros((n,2,2),dtype=int)
 own[np.arange(n),a,b]=1
 hvec=own.sum(axis=2);dvec=own.sum(axis=1)
 donor=peers[:,4]
 hs=peers[:,2];ds=peers[:,3]
 hcount=np.column_stack([v-hs,hs]);dcount=np.column_stack([v-ds,ds])
 C=np.stack([v-hs-ds+donor,ds-donor,hs-donor,donor],axis=1).reshape(n,2,2)
 P=hcount[:,:,None]*dvec[:,None,:]
 Q=hvec[:,:,None]*dcount[:,None,:]
 V=hcount[:,:,None]*dcount[:,None,:]-C
 assert (V>=0).all() and (C>=0).all()
 assert np.array_equal(V.sum((1,2)),v*(v-1))
 denom=v[:,None,None]
 arrays=np.stack([own,P/denom,Q/denom,C/denom,V/(denom*(denom-1))],axis=1)
 assert np.all(abs(arrays.sum((2,3))-1.)<2.e-15)
 diff=arrays[:,0,1,1]-arrays[:,1,1,1]-arrays[:,2,1,1]+arrays[:,3,1,1]
 assert np.all(abs(diff-(v*a*b-hs*b-ds*a+donor)/v)<1.e-15)
 return arrays
def estimate(z,x,mid,final,sig,peers):
 good=(mid>=0)&(peers[:,1]>=12)
 y=z[good];x=x[good];h=mid[good];d=final[good]
 assert np.array_equal(y>1.,d==1)
 n=len(y);mass=sqrt(max(1,n))
 table=distributions(h,d,peers[good])
 counts=np.zeros((5,2,2,2))
 for j in (0,1):
  vals=table[x==j].reshape(-1,20)
  counts[:,j]=np.array([fsum(row) for row in vals.T]).reshape((5,2,2))
 nx=np.bincount(x.astype(int),minlength=2)
 center=(counts.sum(axis=1)+.5)/(n+2.)
 sub=(counts+mass*center[:,None,:,:])/(mass+nx)[None,:,None,None]
 def tr(a):
  denom=a.sum(axis=-1)
  return denom[...,1],a[...,1,1]/denom[...,1],a[...,0,1]/denom[...,0]
 q,r,l=tr(center);qx,rx,lx=tr(sub)
 bq,br,bl=q[:,None],r[:,None],l[:,None]
 if sig=='M':prob=qx*br+(1.-qx)*bl
 if sig=='I':prob=bq*rx+(1.-bq)*bl
 if sig=='B':prob=bq*br+(1.-bq)*lx
 a=(fsum(y[d==0])+.5)/(1+(d==0).sum());b=(fsum(y[d==1])+2.)/(1+d.sum())
 raw=a+(b-a)*prob
 phi=np.log(raw[:,1]/raw[:,0])
 ready=bool(n>=22 and nx.min()>0 and 0<h.sum()<n and 0<d.sum()<n)
 A,P,Q,C,V=raw
 def coupling(control):
  if sig=='I':return (A*control)/(P*Q)
  return (P if sig=='M' else Q)/control
 action=coupling(C)
 factor=np.stack((action,A,P,Q,C,coupling(V),1/action),axis=1)
 weights=(nx+1.)/(n+2.)
 norm=(factor*weights[:,None]).sum(0)
 factor/=np.where(factor[0]==factor[1],factor[0],norm)
 assert np.isfinite(factor).all() and (factor>0.).all() and np.max(abs((factor*weights[:,None]).sum(0)-1.))<1.e-13
 if not ready:factor[:]=1.
 stats=dict(n=n,nh=h.sum(),nd=d.sum(),ready=ready,a=a,b=b)
 entries=[]
 for j in (0,1):
  for m,v in enumerate(VAR):
   entries.append(dict(mode=v,x=j,nx=nx[j],q=q[m],r=r[m],l=l[m],qx=qx[m,j],rx=rx[m,j],lx=lx[m,j],prob=prob[m,j],level=raw[m,j],phi=phi[m],**dict(zip(['n00','n01','n10','n11'],counts[m,j].ravel()))))
 return stats,entries,factor
def issue(xp,K,sig,model):
 x=feature(K,sig)
 ok=(x[:,0]>=0)&model[0]['ready']
 f=np.tile(xp[:,None],(1,8))
 f[ok,:7]*=model[-1][x[ok,0]]
 f[ok,7]*=model[-1][x[ok,1],0]
 return f,ok
