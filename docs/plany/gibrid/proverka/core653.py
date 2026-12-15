"""K656. Own h1 maturation and ratios on the prior XP series."""
from core652 import *
def chosen(days,axes):
 n=len(days)
 vals=np.full((n,17),-1.)
 dates=np.full((n,17),np.datetime64('NaT'),dtype='datetime64[D]')
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<days[-1]))
  start=ids[:-1];end=ids[1:];rows=days.searchsorted(ds[start])
  assert np.array_equal(days[rows],ds[start])
  vals[rows,i]=y[end];dates[rows,i]=ds[end]
 common=(vals>=0).all(1)&(vals>0).any(1)
 inserts=np.full(n,-1)
 idx=np.flatnonzero(common)
 latest=dates[idx].max(1)
 at=days.searchsorted(latest,side='right')
 np.maximum.at(inserts,at,idx)
 j=np.maximum.accumulate(inserts)
 use=np.flatnonzero(j>=0)
 assert (dates[j[use]]<days[use,None]).all() and (dates[j[use]]>days[j[use],None]).all()
 return j,vals,dates
def retract(F,F22):
 mean=lambda z:z.mean(axis=1,keepdims=True)
 mx=lambda z:np.max(abs(z),axis=1,keepdims=True)
 f=F/mean(F)
 a=f-mean(f);w=a/np.where(mx(a)>0,mx(a),1.)
 v=mean(a*w);m=v/8
 x=np.log(F/F22);z=x-mean(x)
 y=z-w*mean(z*w)/np.where(mean(w*w)>0,mean(w*w),1.)
 ok=(mx(a)>1e-12)&(v>1e-12)&(mx(z)>1e-12)&(mx(y)>1e-12)
 u=np.where(ok,y/np.where(ok,mx(y),1.),0.)
 lo=np.zeros_like(m);hi=ok.astype(float)
 for _ in range(64):
  mid=.5*(lo+hi);d=u+mid*w
  pos=8*mid>=mean(f*d*d/(1+m*d))
  hi=np.where(pos,mid,hi);lo=np.where(pos,lo,mid)
 eta=(lo+hi)/2;b=m*(u+eta*w)
 assert (abs(mean(b))<=1.e-10).all() and (abs(b)<=.25).all() and (abs(mean(f/(1+b))-1)<=1.e-10).all()
 return b,m*u,eta[:,0],(~ok)[:,0],(m*eta/np.where(ok,mx(a),1.))[:,0]
def query(days,axes,xp):
 assert (xp>0).all() and np.isfinite(xp).all() and xp.shape==(len(days),17,3)
 j,rv,dates=chosen(days,axes)
 ix=np.flatnonzero(j>=0);jj=j[ix]
 y=rv[jj];F,F22=xp[jj,:,0],xp[jj,:,2]
 r=y/F;M=r.mean(1);q=r/M[:,None];A0=y.sum(1)/F.sum(1);kappa=A0/M-1
 p=xp/xp.sum(axis=1,keepdims=True)
 b,tan,eta,deg,factor=retract(F,F22)
 np.testing.assert_allclose(kappa,np.mean((17*p[jj,:,0]-1)*q,axis=1),rtol=0.,atol=1.e-12)
 np.testing.assert_allclose(np.mean(q*b,axis=1),np.mean(q*tan,axis=1)+factor*kappa,rtol=0.,atol=1.e-12)
 np.testing.assert_allclose(A0,y.sum(1)/(F/(1+b)).sum(1),rtol=1.e-12,atol=1.e-12)
 np.testing.assert_allclose(M*(1+(q*b).mean(1)),(r*(1+b)).mean(1),rtol=1.e-12,atol=1.e-12)
 i,k=np.triu_indices(17,1)
 base=np.sign(F[:,i]-F[:,k])
 rank=lambda a:(base*np.sign(a[:,i]-a[:,k])).mean(1)
 rot=np.roll(q,-1,axis=1)
 allh={}
 for idx,h in enumerate(H):
  X=np.zeros((len(days),17,25))
  X[ix,:,18]=1
  dp=p[ix,:,idx]-p[jj,:,idx]
  for l,(value,false,ctrl) in enumerate([(rank(q),rank(rot),((q-1)**2).mean(1)),((dp*q).sum(1),(dp*rot).sum(1),abs(dp).sum(1)/2),((q*b).mean(1),(rot*b).mean(1),(q*tan).mean(1))]):
   a=6*l
   for c,x in enumerate((value,false,kappa,None,np.log(M),ctrl)):
    X[ix,:,a+c]=x[:,None] if c!=3 else value[:,None]*(q-1)
   X[ix,:,19+l*2]=false[:,None]*(q-1)
   X[ix,:,20+l*2]=ctrl[:,None]*(q-1)
  allh[h]=X
 return allh,j,(ix,dates[jj],M,A0,kappa,eta,deg,q,b,F,F22,p[ix],p[jj])
def check(days,axes,xp):
 full=query(days,axes,xp)
 for n in (1,len(days)):
  cut=[(ds[ds<days[n-1]],y[ds<days[n-1]]) for ds,y in axes]
  piece=query(days[:n],cut,xp[:n].copy())
  for h in H:np.testing.assert_array_equal(piece[0][h],full[0][h][:n])
  np.testing.assert_array_equal(piece[1],full[1][:n])
  for x,y in zip(piece[2],full[2]):np.testing.assert_array_equal(x,y[:len(x)])
 return full
def col(j):
 return list(range(6*j,6*j+6))+[19+2*j,20+2*j]
def pairs_for(axes,days,X,j,h,xp=None,positive=False):
 train=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  init=ids[:-h];end=ids[h:]
  s=ds[init];v=ds[end];u=days.searchsorted(s)
  assert (ds[init+h]==v).all() and (days[u]==s).all()
  use=(X[u,i,18]>0)&((y[end]>0) if positive else (y[end]>=0))
  r=np.zeros(len(u)) if xp is None else y[end]/xp[u,i]
  train.append((s[use],v[use],X[u[use],i][:,col(j)],r[use]))
 return train
def design(seq):
 S,V,Z,Y=map(np.concatenate,zip(*seq))
 vary=np.zeros((17,8),bool)
 for k,(_,_,u,_) in enumerate(seq):
  if len(u):vary[k]=np.ptp(u,axis=0)>1.e-12
 ds,ix,count=np.unique(S,return_inverse=True,return_counts=True)
 wt=1./count[ix]
 m=np.array([fsum(wt*v)/len(ds) for v in Z.T]) if len(ds) else np.zeros(8)
 return ds,V,Z-m if len(S) else np.zeros((0,8)),Y,wt,m,vary
def cosine(mem,j,k):
 Z=design(pool([a[j] for a in mem]))[2][:,[0,k]]
 norm=np.sqrt((Z*Z).sum(0))
 return abs(fsum(Z[:,0]*Z[:,1]))/norm.prod() if min(norm)>1.e-12 else 1.
def regress(mem,c):
 result={}
 for j,t in enumerate('SVA'):
  seq=pool([x[j] for x in mem])
  ds,V,Z,Y,wt,m,vary=design(seq)
  assert (V<c).all() and (ds<c).all()
  for k,mode in enumerate('RLEGUC'):
   cols0=[4,2]+[[0,3],[1,6],[],[0],[3],[5,7]][k]
   q=dict(days=len(ds),last=str(max(V)) if len(V) else '',ids=cols0,n=[len(a[0]) for a in seq],mean=np.zeros((17,4)),scale=np.zeros(4),theta=np.zeros(4),err=0.)
   if len(ds)>=22 and vary.all():
    x=Z[:,cols0]
    scale=np.sqrt(np.einsum('t,ti,ti->i',wt,x,x)/len(ds))
    H0=x/scale
    M=np.einsum('t,ti,tj->ij',wt,H0,H0)+22*np.eye(len(scale))
    y=np.einsum('t,ti->i',wt*(1-Y),H0)
    th=np.linalg.solve(M,y)
    err=max(abs(np.einsum('ij,j->i',M,th)-y))
    assert err<=1.e-10*(1+max(abs(y)))
    q['theta'][:len(th)]=th;q['scale'][:len(th)]=scale;q['mean'][:,:len(th)]=m[cols0]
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
    b=np.where(X[:,:,18]>0,sum(h[:,:,l]*q['theta'][l] for l in range(k)),0.)
   clips[rule]=(abs(b)>.5).sum(0)
   F[:,:,RULES.index(rule)]=path[:,:,1]/(1+np.clip(b,-.5,.5))
 assert np.isfinite(F).all() and (F>0).all()
 return F,clips
