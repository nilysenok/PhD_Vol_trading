"""K655. Dated transitions and independent pooled design."""
from core650 import *
def shape(A,x,y,mask):
 n,d=x.shape
 F=np.zeros((n,d,25))
 F[:,:,24]=1
 F[:,:,18]=x;F[:,:,19]=y;F[:,:,20]=y.mean(1)[:,None]
 for i in range(d):
  j=np.delete(np.arange(d),i)
  alpha=A[i,i];b=A[i,j];c=A[j,i];Q=A[j[:,None],j]
  a=Q.diagonal().copy();B=Q.copy();np.fill_diagonal(B,0)
  xj=x[:,j];yj=y[:,j];mj=mask[:,j];xi=x[:,i]
  op=lambda v,r=xj:sum(v[k]*r[:,k] for k in range(d-1))
  right=lambda v,D:np.einsum('k,kj->j',v,D)
  bB=right(b,B);bQ=right(b,Q)
  a1=np.roll(a,-1)
  F[:,i,21]=alpha**2*op(b)
  F[:,i,0]=op(b*a*(alpha+a))
  F[:,i,1]=op(b*a1*(alpha+a1))
  F[:,i,2]=op(b*(alpha+a),yj)
  F[:,i,5]=op(b)
  F[:,i,22]=op((alpha+a)*bB+right(b*a,B))
  twice=np.einsum('ij,jk->ik',B,B)
  diag=twice.diagonal().copy()
  np.fill_diagonal(twice,0)
  altered=np.empty_like(twice)
  for l in range(d-1):
   ids=np.delete(np.arange(d-1),l)
   altered[l,l]=b[l];altered[ids,l]=b[np.roll(ids,-1)]
  F[:,i,6]=op(right(b,twice))
  F[:,i,7]=op(np.sum(altered*twice,axis=0))
  F[:,i,8]=op(bB,yj)
  F[:,i,11]=op(b*diag)
  F[:,i,23]=xi*alpha*op(b*c,mj)
  F[:,i,12]=xi*op(bQ*c,mj)
  F[:,i,13]=xi*op(bQ*c,np.roll(mj,-1,axis=1))
  F[:,i,14]=op(bQ,mj*yj)
  F[:,i,17]=xi*fsum(bQ*c)
 for k in (0,6,12):
  F[:,:,k+3]=F[:,:,k].mean(1)[:,None]
  F[:,:,k+4]=F[:,:,k]-F[:,:,k+3]
 return F
def query(days,axes,h):
 dates=np.unique(np.concatenate([t for t,y in axes]))
 Z=measures(axes,dates)
 ix=dates.searchsorted(days)-1
 prior=Z[:ix[0]]
 left,m,A,C,q,ok,s,err=estimate(prior)
 ym=prior[left+1].mean(0) if len(left) else np.zeros(17)
 end=dates[left+1]
 assert (end<dates[ix[0]]).all() and (dates[ix]<days).all() and ix.min()>=1
 valid=ok&np.isfinite(Z[ix]).all(1)&np.isfinite(Z[ix-1]).all(1)
 F=np.zeros((len(days),17,25))
 F[valid]=shape(A,Z[ix[valid]-1]-m,Z[ix[valid]]-ym,Z[ix[valid]]>0)
 return F,dates[ix-1],dates[ix],(end,m,ym,A,C,q,ok,s,err)
def check(days,axes,h):
 a=query(days,axes,h)
 for n in (1,len(days)):
  z=query(days[:n],[(d[d<days[n-1]],y[d<days[n-1]]) for d,y in axes],h)
  for ix in [0,1,2]:np.testing.assert_array_equal(a[ix][:n],z[ix])
  for x,y in zip(a[3],z[3]):np.testing.assert_array_equal(x,y)
 return a
def col(j):
 return list(range(6*j,6*j+6))+[18,19,20,21+j]
def pairs_for(axes,days,X,j,h,xp=None,positive=False):
 train=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  init=ids[:-h];end=ids[h:]
  s=ds[init];v=ds[end];u=days.searchsorted(s)
  assert (ds[init+h]==v).all() and (days[u]==s).all()
  use=(X[u,i,24]>0)&((y[end]>0) if positive else (y[end]>=0))
  r=np.zeros(len(u)) if xp is None else y[end]/xp[u,i]
  train.append((s[use],v[use],X[u[use],i][:,col(j)],r[use]))
 return train
def design(seq):
 S,V,Z,Y=map(np.concatenate,zip(*seq))
 i=np.repeat(np.arange(17),[len(a[0]) for a in seq])
 m=np.zeros((17,10));vary=np.zeros_like(m,dtype=bool)
 for k,(_,_,u,_) in enumerate(seq):
  if len(u):
   m[k]=[fsum(col)/len(col) for col in u.T]
   vary[k]=np.ptp(u,axis=0)>1.e-12
 ds,ix,count=np.unique(S,return_inverse=True,return_counts=True)
 wt=1./count[ix]
 return ds,V,Z-m[i] if len(i) else np.zeros((0,10)),Y,wt,m,vary
def regress(mem,c):
 result={}
 for j,t in enumerate('SVA'):
  seq=pool([x[j] for x in mem])
  ds,V,Z,Y,wt,m,vary=design(seq)
  assert (V<c).all() and (ds<c).all()
  for k,mode in enumerate('RLEGUC'):
   cols0=[6,7,8,9,2]+([] if k==2 else [k])
   q=dict(days=len(ds),last=str(max(V)) if len(V) else '',ids=cols0,n=[len(a[0]) for a in seq],mean=np.zeros((17,6)),scale=np.zeros(6),theta=np.zeros(6),err=0.)
   if len(ds)>=22 and vary.all():
    x=Z[:,cols0]
    scale=np.sqrt(np.einsum('t,ti,ti->i',wt,x,x)/len(ds))
    H0=x/scale
    M=np.einsum('t,ti,tj->ij',wt,H0,H0)+22*np.eye(len(scale))
    y=np.einsum('t,ti->i',wt*(1-Y),H0)
    th=np.linalg.solve(M,y)
    err=max(abs(np.einsum('ij,j->i',M,th)-y))
    assert err<=1.e-10*(1+max(abs(y)))
    q['theta'][:len(th)]=th;q['scale'][:len(th)]=scale;q['mean'][:,:len(th)]=m[:,cols0]
    q['err']=err
   result[t+mode]=q
 return result
def forecasts(path,X,fit):
 F=np.empty((*X.shape[:2],23));F[:,:,:5]=path
 clips={}
 for j,t in enumerate('SVA'):
  for mode in 'RLEGUC':
   rule=t+mode;q=fit[rule];b=np.zeros_like(path[:,:,1])
   if q['scale'][0]:
    k=len(q['ids']);ids=[col(j)[a] for a in q['ids']]
    h=(X[:,:,ids]-q['mean'][:,:k])/q['scale'][:k]
    b=np.where(X[:,:,24]>0,sum(h[:,:,l]*q['theta'][l] for l in range(k)),0.)
   clips[rule]=(abs(b)>.5).sum(0)
   F[:,:,RULES.index(rule)]=path[:,:,1]/(1+np.clip(b,-.5,.5))
 assert np.isfinite(F).all() and (F>0).all()
 return F,clips
