from core744 import *
from scipy.linalg import svd
from datetime import date,timedelta
epoch=date(1970,1,1);day=timedelta(days=1)
phases='PHN'
def events(y):
 a=[]
 for m,d in ((1,1),(7,4),(11,11),(12,25)):
  x=date(y,m,d)
  a.append(x+{5:-1,6:1}.get(x.weekday(),0)*day)
 for m,w,n in ((1,0,3),(2,0,3),(5,0,-1),(9,0,1),(10,0,2),(11,3,4)):
  a.append([date(y,m,i) for i in range(1,32 if m==5 else 29) if date(y,m,i).weekday()==w][n-1 if n>0 else n])
 return a
@lru_cache(None)
def holidays(y0,y1):
 z={d for y in range(y0-1,y1+2) for d in events(y)}
 def adj(d,inc):
  d+=inc
  while d in z or d.weekday()>4:d+=inc
  return d
 return tuple(sorted((adj(d,t)-epoch).days if t else (d-epoch).days for d in z) for t in [-day,None,day])
def civil(d):
 y0=(epoch+int(d.min())*day).year;y1=(epoch+int(d.max())*day).year
 return np.stack([np.isin(d,u) for u in holidays(y0,y1)],axis=-1).astype('u1')
def arrivals(p,horizons):
 n,m=p.shape
 r=np.zeros((n,max(horizons)))
 r[:,0]=1.
 mass=np.zeros((n,m,len(horizons)))
 for j in range(m):
  u=p[:,j,None]
  mass[:,j]=u*r[:,np.array(horizons)-1]
  r[:,1:]=r[:,1:]*(1-u)+r[:,:-1]*u
  r[:,0]*=1-p[:,j]
 tail=np.column_stack([r[:,:h].sum(1) for h in horizons])
 np.testing.assert_allclose(mass.sum(1)+tail,1.,atol=1.e-13,rtol=0.)
 return mass,tail
def basis(g):
 z=civil(g)
 return np.concatenate([np.eye(7)[weekday(g)],np.eye(12)[month(g)%12],((weekday(g)==4)&(number(g)<=7))[...,None],(z.sum(-1)>1)[...,None],z],axis=-1)
def scenario(s,p,horizons):
 fixed=s[:,None]+np.arange(1,111)
 fixed=np.sort(np.where((weekday(fixed)<5)&~fest(fixed),fixed,10**8),axis=1)[:,np.array(horizons)-1]
 mass,tail=arrivals(p,horizons)
 days=s[:,None]+np.arange(1,p.shape[1]+1)
 z=np.einsum('nth,nti->nhi',mass,basis(days))+tail[:,:,None]*basis(fixed)
 A={h:np.eye(4)[Apath(s,s-1,h)] for h in horizons}
 archive=forecast(s,s-1,p,A,horizons)
 out={}
 for j,h in enumerate(horizons):
  joint,t=archive[h]
  control=joint[:,:,[1,3]].sum(-1)
  np.testing.assert_allclose(tail[:,j],t,atol=1.e-13,rtol=0)
  np.testing.assert_allclose(z[:,j,19],control[:,2],atol=1.e-13,rtol=0)
  out[h]=np.column_stack([z[:,j,:19],control,z[:,j,21:],z[:,j,20],tail[:,j]])
 return out
def panel(s,cal,cut):
 rates,w=weight([t[t<cut] for t in cal],cut)
 grid=s[:,None]+np.arange(1,67)
 prob=rates[1][weekday(grid)+7*fest(grid)]
 cache={a:scenario(s,prob*a,H) for a in np.unique(w)}
 return {h:np.stack([cache[a][h] for a in w],axis=1) for h in H}
def space(X):
 u,s,v=svd(X,full_matrices=False,lapack_driver='gesvd')
 return u[:,s>s[0]*1.e-9]
def geometry(block):
 n,m,r=block.shape
 full=np.column_stack([np.tile(np.eye(m),(n,1)),block[:,:,:25].reshape(n*m,25)])
 rank=space(full).shape[1]
 out=[]
 for k in range(3):
  x=full[:,k-3];u=space(np.delete(full,k-3,axis=1))
  diff=x-np.einsum('ij,j->i',u,np.einsum('ij,i->j',u,x))
  rms=np.sqrt((diff**2).mean()) if u.shape[1]!=rank else 0.
  if 0<rms<1.e-6:assert np.abs(np.einsum('ij,i->j',u,diff)).max()<1.e-12
  out.append(dict(rank=rank,without=u.shape[1],rms=rms,mean=x.mean(),square=(x*x).mean(),tail=block[:,:,-1].max(),mixed=((block[:,:,22:25]>1.e-12).sum(-1)>1).sum(),overlap=(block[:,:,-2]>1.e-12).sum()))
 return out
