"""K634. Personal open queues on the common short response calendar."""
from core620 import *
RULES='B XP T P OR A'.split()+[s+l for s in 'MIB' for l in 'RLFEGW']
OTHERS=np.array([[j for j in range(17) if i!=j] for i in range(17)])
def pairs(axes,issues,end):
 # Physical close before end. Never inspect a maturity past horizon 1.
 j=issues[issues<end]; cols=[]
 for ds,y in axes:
  size=ds.searchsorted(end)
  ids=ds[:size].searchsorted(j)
  ok=ids+1<size
  idx=ids[ok]
  good=(ds[idx]==j[ok])
  for h in (1,):
   good&=(ds[idx+h]!=np.datetime64('2015-01-20'))&(y[idx+h]>0)&np.isfinite(y[idx+h])
  a=np.full((len(j),1),np.datetime64('NaT'),dtype='datetime64[D]')
  a[np.flatnonzero(ok)[good]]=ds[idx[good,None]+[1]]
  cols.append(a)
 same=np.all(np.array(cols)==cols[0],axis=(0,2))
 tri=np.column_stack([j[same],cols[0][same]])
 assert (tri<end).all() and (np.diff(tri,axis=0)>np.timedelta64(0,'D')).all()
 return tri
def calendar631(axes,days,issues):
 tri=pairs(axes,issues,days[-1])
 ready=tri[:,1].searchsorted(days)
 prev=np.column_stack([ds.searchsorted(tri[:,0]).searchsorted(ds.searchsorted(days)-22) for ds,y in axes])
 opened=ready[:,None]-prev
 assert (opened>=0).all() and (opened<=21).all()
 marks=np.full((len(days),17,4),np.datetime64('NaT'),dtype='datetime64[D]')
 for arr,off,ok in [(np.broadcast_to(ready[:,None],prev.shape),0,opened>0),(prev,2,prev>0)]:
  marks[:,:,off:off+2][ok]=tri[arr[ok]-1][:,[0,1]]
 return tri,opened,prev,marks
def content(Y,F):
 r=Y/F
 l=(r-1)/(1+r)
 m=np.ascontiguousarray(l[:,OTHERS]).mean(2)
 d=(l-m)/2
 b=(Y>F)[:,OTHERS].astype(float)
 x=np.zeros((*m.shape,8))
 x[:,:,0]=m;x[:,:,1]=l;x[:,:,2]=d;x[:,:,3]=np.roll(d,-1,axis=1)
 b0,b1=b[:-1],b[1:]
 shift=np.roll(b1,-1,axis=2)
 np.testing.assert_array_equal(b1.sum(2),shift.sum(2))
 p=b0.mean(2)*b1.mean(2)
 x[1:,:,4]=4*((b0*b1).mean(2)-p)
 x[1:,:,5]=4*((b0*shift).mean(2)-p)
 x[1:,:,6]=p
 x[:,:,7]=abs(m)
 assert np.isfinite(x).all() and (abs(x)<=1.).all()
 return x
def segment(u,right,width):
 # Inclusive first, exclusive last. Adjacent pairs use second observation index.
 result=np.zeros((*width.shape,12))
 for n in range(2,22):
  i,j=np.where(width==n)
  stop=right[i,j]
  assert (stop>=n).all()
  a=u[stop[:,None]-np.arange(n,0,-1),j[:,None]]
  half=n//2
  v=np.zeros((len(i),12))
  v[:,:2]=a[:,:,:2].mean(1);v[:,2]=a[:,-1,0]
  v[:,3:5]=.5*(a[:,-half:,2:4].mean(1)-a[:,:half,2:4].mean(1))
  v[:,5]=.5*(a[:,-1,2]-a[:,-2,2])
  v[:,6:8]=a[:,1:,4:6].mean(1);v[:,8]=a[:,-1,4]
  v[:,9]=a[:,:,7].mean(1);v[:,10]=a[:,:,2].mean(1)
  v[:,11]=a[:,1:,6].mean(1)
  result[i,j]=v
 return result
def features(axes,days,issues,issued):
 tri,op,closed,marks=calendar631(axes,days,issues)
 loc=issues.searchsorted(tri[:,0]);assert np.array_equal(issues[loc],tri[:,0])
 y=np.column_stack([vals[d.searchsorted(tri[:,1])] for d,vals in axes])
 u=content(y,issued[1][loc,:,1])
 X=np.zeros((len(days),17,18))
 X[:,:,0]=op;X[:,:,1]=closed;X[:,:,2]=np.where(op>=2,op/21,0.)
 X[:,:,3:15]=segment(u,op+closed,op)
 X[:,:,15:]=segment(u,closed,np.minimum(op,closed))[:,:,[0,3,6]]
 assert np.isfinite(X).all() and np.max(abs(X[:,:,2:]))<=1.+1.e-13
 return X,marks,tri
def column(r):
 if r=='A':return 2
 j='MIB'.index(r[0])
 return 15+j if r[1]=='W' else 12+j if r[1]=='E' else 3+3*j+'RLF'.index('R' if r[1]=='G' else r[1])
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
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,19))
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
 assert F.shape[-1]==24 and np.isfinite(F).all() and (F>0).all()
 return F
