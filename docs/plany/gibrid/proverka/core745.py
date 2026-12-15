from core744 import weekday,number,fest,weight,earlier,kernel,forecast,Apath,tags,np,H,NAMES,marks
from core743 import centre,predict,stats,past,status
from math import fsum
from scipy.linalg import svd
rules='U C G Gi M Mi F Fi'.split()
def phi(t):
 return np.concatenate([np.eye(7)[weekday(t)],(number(t)<=3)[...,None],(number(t)<=7)[...,None]],axis=-1)
def actual(a,q,v):
 return np.column_stack((phi(v)-phi(q),np.array([0,1,-1,0])[tags(a,q,v)]))
def measure(t,i,v,cal):
 out=np.empty((len(i),12))
 for j,ds in enumerate(cal):
  sel=i==j
  pos=ds.searchsorted(v[sel].astype(int))
  assert (pos>=2).all() and (ds[pos]==v[sel].astype(int)).all()
  out[sel]=actual(ds[pos-2],ds[pos-1],ds[pos])
 return out
def forward(s,d,p,horizons):
 a={h:np.eye(4)[Apath(s,d,h)] for h in horizons}
 laws=forecast(s,d,p,a,horizons)
 K=kernel(p);sums=K.sum(2)
 days=s[:,None]+np.arange(K.shape[1])
 basis=phi(days)
 grid=s[:,None]+np.arange(1,111)
 fixed=np.sort(np.where((weekday(grid)<5)&~fest(grid),grid,10**8),axis=1)
 schedule=np.column_stack([s,fixed])
 mass=np.zeros(K.shape[:2]);mass[:,0]=1.
 out={}
 for h in range(1,max(horizons)+1):
  old=mass*sums
  mass=np.einsum('ni,nij->nj',mass,K)
  if h not in horizons:continue
  law,tail=laws[h]
  X=np.einsum('ni,nij->nj',mass-old,basis)
  X+=tail[:,None]*(phi(schedule[:,h])-phi(schedule[:,h-1]))
  assert abs(X[:,:7].sum(1)).max()<1.e-12
  out[h]=np.column_stack([X,law[:,:,1]-law[:,:,2]])
 return out
def expected(s,cut,cal,horizons=H):
 rates,f=weight([a[a<cut] for a in cal],cut)
 dates=s[:,None]+np.arange(1,67)
 prob=rates[1][weekday(dates)+7*fest(dates)]
 cache={};out={h:[] for h in horizons}
 for i,ds in enumerate(cal):
  d=earlier(ds,s);key=f[i],d.tobytes()
  if key not in cache:cache[key]=forward(s,d,prob*f[i],horizons)
  for h in horizons:out[h].append(cache[key][h])
 return {h:np.stack(a,1) for h,a in out.items()}
def personal(i,r,y,t):
 return (np.bincount(i,weights=r*y,minlength=17)+22*t)/(22+np.bincount(i,weights=r*r,minlength=17))
def model(data,mode,A):
 t,i,v,_,e=data
 b=centre(data,mode)
 days,j,n=np.unique(t,return_inverse=True,return_counts=True)
 p=.5*(e[:,mode,-1]-e[:,mode,-2])
 co=np.zeros((12,8));by=np.broadcast_to(co,(17,12,8)).copy()
 params=[]
 if len(days)<22 or len(np.unique(i))<17:return b,by,params
 w=1/n[j];root=np.sqrt(w)
 X=A[:,:9];Z=A[:,9:]
 u,d,r=svd(X*root[:,None],full_matrices=False,lapack_driver='gesvd')
 B=np.einsum('ij,i->j',r,np.einsum('ij,i->j',u,root*p)*d/(d*d+22))
 assert abs(np.einsum('ij,i->j',X,w*(p-np.einsum('ij,j->i',X,B)))-22*B).max()<1.e-11
 by[:,:9,1:]=B[None,:,None]
 k=(d*d>1.e-10*max(1.,d[0]**2)).sum()
 err=p-np.einsum('ij,j->i',X,B)
 for idx,name in enumerate(marks):
  z=Z[:,idx]
  g=np.einsum('ij,i->j',r[:k],np.einsum('ij,i->j',u[:,:k],root*z)/d[:k])
  res=z-np.einsum('ij,j->i',X,g)
  assert abs(np.einsum('ij,i->j',X,w*res)).max()<1.e-9
  energy=fsum(w*res**2)
  theta=0.;person=np.zeros(17)
  if energy>1.e-12:
   theta=fsum(w*res*err)/(22+energy)
   person=personal(i,res,err,theta)
   for a,j0 in [(np.full(17,theta),2+2*idx),(person,3+2*idx)]:
    by[:,:9,j0]-=np.outer(a,g)
    by[:,idx+9,j0]=a
  params.append(dict(signal=name,theta=theta,energy=energy,dates=len(np.unique(v[z!=0])),discord=len(np.unique(t[(z!=0)&(p!=0)])),**dict(zip(NAMES,person))))
 return b,by,params
def issue(model,A):
 b,by,_=model
 dirs=np.einsum('sij,ijk->sik',A,by)
 return [predict(b,d,1.) for d in np.moveaxis(dirs,-1,0)]
