"""K636: per-cell weighted projection and direct short-window statistics."""
from core631 import *
RULES='B XP T P OR'.split()+[s+l for s in 'MJB' for l in 'RLEGUC']
def temporal(mat,rotate):
 # Last two dimensions are time and donor. Use a bilinear form of centered vectors.
 d=mat-mat.mean(axis=2,keepdims=True)
 e=np.roll(d,-1,axis=2) if rotate else d
 n=mat.shape[1];assert n>=2
 adj=(d[:,:-1]*e[:,1:]).sum((1,2))/(4*(n-1))
 tot=(d.sum(1)*e.sum(1)).sum(1)-(d*e).sum((1,2))
 return adj,tot/(4*n*(n-1))
def features(axes,days,issues,issued,jump):
 tri,op,closed,marks=calendar631(axes,days,issues)
 loc=issues.searchsorted(tri[:,0]);assert np.array_equal(issues[loc],tri[:,0])
 y=[];fra=[]
 for (ds,rv),(jd,jr,jv) in zip(axes,jump):
  idx=ds.searchsorted(tri[:,1])
  np.testing.assert_array_equal(ds,jd);np.testing.assert_array_equal(ds[idx],tri[:,1])
  np.testing.assert_array_equal(rv[idx],jr[idx])
  y.append(rv[idx]);fra.append(jv[idx]/rv[idx])
 Y=np.column_stack(y);q=np.column_stack(fra)
 assert np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
 F=issued[1][loc,:,1]
 ell=(Y-F)/(Y+F);m=np.ascontiguousarray(ell[:,OTHERS]).mean(2);d=(ell-m)/2
 comp=np.stack([m,ell,m,d*q,d*np.roll(q,-1,axis=1),d],axis=2)
 hit=(Y>F)[:,OTHERS].astype(float)
 x=np.zeros((*op.shape,12));x[:,:,0]=op;x[:,:,1]=closed
 for n in range(2,22):
  i,j=np.where(op==n)
  start=closed[i,j]
  idx=start[:,None]+np.arange(n)
  arr=comp[idx,j[:,None]]
  x[i,j,3:9]=arr.mean(1)
  x[i,j,5]=arr[:,-1,0]
  a=hit[idx,j[:,None]]
  for rotate in (False,True):
   adj,allpairs=temporal(a,rotate)
   x[i,j,9+int(rotate)]=(adj-allpairs)/2
   if not rotate:x[i,j,11]=adj
 assert np.isfinite(x).all() and (abs(x[:,:,3:])<=1).all()
 return x,marks,tri
def project(raw,means,known):
 center=(raw-means)/2
 parts=[]
 for j in range(0,9,3):
  parts.extend([center[...,j],center[...,j+1],center[...,j+2],center[...,j],raw[...,j]/2,means[...,j]/2])
  assert np.max(abs(parts[-2]-parts[-1]-parts[-6]),initial=0.)<=1.e-14
 return np.where(known[...,None],np.stack(parts,axis=-1),0.)
def solve(mem,c,key,params,cells):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,13))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 ds,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];ids=x[:,-1].astype(int);o=x[:,0].astype(int)
 count=np.zeros((17,22),int);means=np.zeros((17,22,9))
 for i,k in np.unique(np.column_stack([ids,o]),axis=0):
  mask=(ids==i)&(o==k)
  ws=w[mask];tot=fsum(ws)
  rows=x[mask,3:12]
  mu=means[i,k]=[fsum(ws*r0)/tot if np.ptp(r0)>0 else r0[0] for r0 in rows.T]
  count[i,k]=len(rows)
  assert np.max(abs(np.einsum('i,ij->j',ws,(rows-mu)/2)))<=1.e-10
  cells.append(dict(**key,ticker=NAMES[i],o=k,count=len(rows),weight=tot,**{'x'+str(l):val for l,val in enumerate(mu)}))
 arr=project(x[:,3:12],means[ids,o],count[ids,o]>0)
 beta={}
 for idx,rule in enumerate(RULES[5:]):
  col=arr[:,idx]
  X=np.zeros((len(s),18))
  if rule.endswith('G'):X[:,0]=col
  else:
   X[:,0]=col/np.sqrt(2.)
   X[np.arange(len(s)),ids+1]=X[:,0]
  b,d,A,t,delta=fit(X,r,w,len(ds)>=22 and np.ptp(col)>0)
  if len(ds)>=22 and np.ptp(col)==0:assert t==0,(key,rule,col[0])
  params.append(dict(**key,rule=rule,N=len(ds),last=str(v.max()) if len(v) else '',norm=d,energy=A,step=t,delta=delta,**{'b'+str(k):z for k,z in enumerate(b)}))
  beta[rule]=b
 return beta,count,means
def predict(path,X,fitted):
 beta,count,means=fitted
 i=np.arange(17);k=X[:,:,0].astype(int)
 x=X.copy();x[:,:,2]=count[i,k]
 arr=project(x[:,:,3:],means[i,k],x[:,:,2]>0)
 series=[]
 for idx,r in enumerate(RULES[5:]):
  b=beta[r]
  scale=b[0] if r.endswith('G') else (b[0]+b[1:])/np.sqrt(2.)
  den=1.+arr[:,:,idx]*scale
  assert den.min()>=.5-1.e-13 and den.max()<=1.5+1.e-13
  series.append(path[:,:,1]/den)
 F=np.concatenate([path,np.stack(series,axis=-1)],axis=-1)
 assert F.shape[-1]==23 and np.isfinite(F).all() and (F>0).all()
 return x,F
