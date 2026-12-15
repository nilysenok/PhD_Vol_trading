from core774 import *
from core759 import factor
from math import fsum
import mpmath as mp
mp.mp.dps=80
def spectral(g):
 _,_,full=factor(g)
 r,q,sub=factor(g[:-1,:-1])
 v=g[g.rows-1,g.cols-1]
 rem=0
 if len(full)>len(sub):
  p=q.T*g[:-1,g.cols-1]
  rem=v-mp.fsum(p[j]**2/r[j] for j in sub)
 assert 0<=rem<=v
 return len(full),len(sub),float(mp.sqrt(v)),float(mp.sqrt(rem))
def features(x):
 x=x[x[...,0]==1]
 q=x[:,45:49].sum(1)
 d=x[:,51]
 z0,z1,z2,z3=x[:,45:49].T
 alt=2*z2-z1-z3
 np.testing.assert_equal(x[:,52:],np.column_stack([4*z0-q,3*z1+z0-q,q-d]))
 return np.column_stack([np.full(len(q),unit),x[:,1]*(unit//50),x[:,4:43:10].sum(1)*(unit//50),x[:,7:43:10].sum(1)*(unit//50),x[:,43],x[:,50],q,z0,x[:,10:43:10],x[:,12:43:10],alt,z1,d,x[:,52:55]])
def geo(x):
 f=features(x);n=len(f)
 if n:
  z=f.astype(object)
  gram=mp.matrix((z.T@z).tolist())/(n*unit**2)
 for j,k in enumerate('abc'):
  idx=list(range(7+(j==1)))
  for order in range(3):
   if order==1:idx+=list(range(8,16+(j==1)))
   if order==2:idx.append([7,17,18][j])
   take=idx+[19+j]
   r,r0,u,t=spectral(mp.matrix([[gram[i,l] for l in take] for i in take])) if n else (0,0,0.,0.)
   if order==2:assert r==r0 and t==0
   yield dict(signal=k,strong=order,n=n,rank=r,without=r0,raw=u,rms=t)
def extract(s,v,y,mask,h,z,hs,xp):
 assert (xp>0).all() and (mask<=(y>0)).all()
 a,i=np.where(mask)
 parts=np.empty((len(i),7),dtype=np.int64)
 for j,(ds,f) in enumerate(hs):
  w=i==j
  ix=ds.searchsorted(s[a[w]])
  np.testing.assert_equal(ds[ix],s[a[w]])
  np.testing.assert_equal(ds[ix+h],v[mask][w])
  parts[w]=f[ix+h,43:50]
 assert (parts>=0).all() and (parts.sum(1)==unit).all()
 return (s[a],i,v[mask],z[mask,0],z[mask,52:55],y[mask]/xp[mask],parts)
def counts(parts,names=NAMES,cut=None):
 if parts:
  s,i,v,g,b,r,w=(np.concatenate(q) for q in zip(*parts))
  assert (s<v).all() and (cut is None or (v<cut).all())
 else:
  s=v=np.array([],dtype='datetime64[D]');i=g=r=np.array([],int);b=np.empty((0,3));w=np.empty((0,7))
 nms=len(names)
 c=[dict(ticker=t,n=int(sum(i==j)),ready=int(g[i==j].sum()),tail=int(((i==j)&(r>2)).sum())) for j,t in enumerate(names)]
 stat={}
 for j,k in enumerate('abc'):
  stat[k]={}
  for z,cond in [('p',b[:,j]>0),('n',b[:,j]<0)]:
   assert g[cond].all()
   a=np.bincount(i[cond],minlength=nms)
   for e,t in zip(c,a):e[k+z]=int(t)
   for field,t in zip(['days','names','min'],[len(np.unique(s[cond])),np.count_nonzero(a),a.min()]):
    stat[k][z+'_'+field]=int(t)
 for j,e in enumerate(c):
  for col,hit in [('r',i==j),('t',(i==j)&(r>2))]:
   e[col]=fsum(r[hit])
   for l,row in enumerate(w[hit].T): e[col+str(l)]=fsum(r[hit]*row/unit)
   assert abs(e[col]-fsum(e[col+str(l)] for l in range(7)))<=1e-14*max(1,e[col])
 return c,stat,dict(days=len(np.unique(s)),n=len(s),names=len(np.unique(i)),last=str(max(v)) if len(v) else '')
