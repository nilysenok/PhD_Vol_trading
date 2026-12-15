"""K635. Direct windows for independent evaluation."""
from core631 import *
RULES='B XP T P OR A'.split()+[s+l for s in 'MIB' for l in 'RLFEGWZ']
def terms(Y,F,A):
 assert Y.shape==F.shape==A.shape
 scale=np.maximum.reduce([Y,F,A])
 assert np.isfinite(scale).all() and (np.minimum.reduce([Y,F,A])>0).all()
 y,f,a=(v/scale for v in (Y,F,A))
 z=(y-f)/(y+f);u=(y-a)/(y+a);d=(f-a)/(f+a)
 err=abs((u-z)-2*y*(f-a)/((y+f)*(y+a)))
 assert (err<1.e-14).all()
 m=np.median(np.stack([z,u,np.zeros_like(z)]),axis=0)
 i=(u-z)*.5
 assert (abs(i)<=abs(d)+1.e-14).all()
 b=(Y>A).astype(int)-(Y>F).astype(int)
 return m,i,b,d,z,err
def curve(axes,tri,issues,issued):
 loc=issues.searchsorted(tri[:,0]);assert np.array_equal(issues[loc],tri[:,0])
 y=np.column_stack([vals[d.searchsorted(tri[:,1])] for d,vals in axes])
 f,a=(issued[h][loc,:,1] for h in (1,5))
 m,i,b,d,z,err=terms(y,f,a)
 above=y>np.maximum(f,a);below=y<np.minimum(f,a)
 audit=dict(records=y.size,above=above.sum(),below=below.sum(),flips=(b!=0).sum(),flip_days=(b!=0).any(1).sum(),error=err.max(initial=0.))
 def others(arr):return np.ascontiguousarray(arr[:,OTHERS]).mean(2)
 def contrast(arr):return (arr-others(arr))/2
 def cov(arr,shift=False):
  out=np.zeros_like(y)
  mat=arr[:,OTHERS].astype(float)
  val=mat-mat.mean(axis=2,keepdims=True)
  nextday=val[1:]
  if shift:
   moved=np.roll(nextday,-1,axis=2)
   np.testing.assert_array_equal(np.sort(moved,axis=2),np.sort(nextday,axis=2))
   nextday=moved
  out[1:]=(val[:-1]*nextday).mean(2)
  return out
 rel=contrast(i)
 vals=np.stack([others(m),rel,cov(b),m,np.roll(rel,-1,axis=1),cov(b,True),others(d),contrast(d),cov(np.sign(f-a)),others(z),contrast(z),cov(2*(y>f).astype(int)-1)],axis=2)
 assert (abs(vals)<=1+1.e-14).all()
 return vals,audit
def actions(vals,stop,width):
 means=np.zeros((*width.shape,12));last=np.zeros((*width.shape,3))
 for n in range(2,22):
  i,j=np.where(width==n)
  a=vals[stop[i,j,None]-np.arange(n,0,-1),j[:,None]]
  means[i,j]=a.mean(1)
  means[i,j,2::3]=a[:,1:,2::3].mean(1)
  last[i,j]=a[:,-1,:3]
 return means,last
def features(axes,days,issues,issued):
 assert len(issued[1])==len(issued[5])==len(issues)
 tri,o,p,marks=calendar631(axes,days,issues)
 vals,_=curve(axes,tri,issues,issued)
 x,last=actions(vals,o+p,o)
 out=np.zeros((*o.shape,21))
 out[:,:,0]=o;out[:,:,1]=p;out[:,:,2]=np.where(o>=2,o/21.,0.)
 out[:,:,3:12:3]=x[:,:,:3];out[:,:,4:12:3]=x[:,:,3:6];out[:,:,5:12:3]=last
 out[:,:,12:15]=x[:,:,6:9]
 out[:,:,15:18]=actions(vals,p,np.minimum(o,p))[0][:,:,:3]
 out[:,:,18:]=x[:,:,9:12]
 return out,marks,tri
def column(r):
 if r=='A':return 2
 j='MIB'.index(r[0])
 return 18+j if r[1]=='Z' else 15+j if r[1]=='W' else 12+j if r[1]=='E' else 3+3*j+'RLF'.index('R' if r[1]=='G' else r[1])
def labels(ax,days,h,X,path):
 ids=np.broadcast_to(np.arange(17),X.shape[:2])
 s,v,x,r=examples(ax,days,h,np.concatenate([X,ids[:,:,None]],axis=-1),path[:,:,1])
 ok=x[:,0]>=2
 return s[ok],v[ok],x[ok],r[ok]
def fit(X,r,w,active):
 if not active:return np.zeros(18),0.,0.,0.,0.
 a=np.einsum('ij,i->j',X,w*(r-1))
 d=np.linalg.norm(a)
 if d==0:return np.zeros(18),0.,0.,0.,0.
 u=-a/d
 z=np.einsum('ij,j->i',X,u)
 assert np.max(abs(z))<=1.+1.e-13
 A=fsum(w*z*z)
 t=min(.5,d/(22+4*A));b=t*u
 step=np.einsum('ij,j->i',X,b)
 delta=fsum(w*(r*step-np.log1p(step)))
 assert np.isfinite(delta) and delta<=-t*d+2*A*t*t+1.e-9
 return b,d,A,t,delta
def solve(mem,c,key,params):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,22))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 ds,j,n=np.unique(s,return_counts=True,return_inverse=True)
 ids=x[:,-1].astype(int)
 beta={}
 for rule in RULES[5:]:
  col=x[:,column(rule)]
  X=np.zeros((len(s),18))
  if rule.endswith('G'):X[:,0]=col
  else:
   X[:,0]=col/np.sqrt(2.)
   X[np.arange(len(s)),ids+1]=X[:,0]
  b,d,A,t,delta=fit(X,r,1/n[j],len(ds)>=22)
  params.append(dict(**key,rule=rule,N=len(ds),last=str(v.max()) if len(v) else '',norm=d,energy=A,step=t,delta=delta,**{'b'+str(k):z for k,z in enumerate(b)}))
  beta[rule]=b
 return beta
def predict(path,X,beta):
 series=[]
 for r in RULES[5:]:
  b=beta[r]
  scale=b[0] if r.endswith('G') else (b[0]+b[1:])/np.sqrt(2.)
  den=1.+X[:,:,column(r)]*scale
  assert den.min()>=.5-1.e-13 and den.max()<=1.5+1.e-13
  series.append(path[:,:,1]/den)
 F=np.concatenate([path,np.stack(series,axis=-1)],axis=-1)
 assert F.shape[-1]==27 and np.isfinite(F).all() and (F>0).all()
 return F
