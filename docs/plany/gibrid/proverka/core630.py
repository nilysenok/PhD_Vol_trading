"""K633. Personal open queues on the common short response calendar."""
from core620 import *
RULES='B XP T P OR A'.split()+[s+l for s in 'MIB' for l in 'RLFEG']
OTHERS=np.array([[j for j in range(17) if i!=j] for i in range(17)])
def pairs(axes,issues,end):
 # Physical close before end. Never inspect a maturity past horizon 5.
 j=issues[issues<end]; cols=[]
 for ds,y in axes:
  size=ds.searchsorted(end)
  ids=ds[:size].searchsorted(j)
  ok=ids+5<size
  idx=ids[ok]
  good=(ds[idx]==j[ok])
  for h in (1,5):
   good&=(ds[idx+h]!=np.datetime64('2015-01-20'))&(y[idx+h]>0)&np.isfinite(y[idx+h])
  a=np.full((len(j),2),np.datetime64('NaT'),dtype='datetime64[D]')
  a[np.flatnonzero(ok)[good]]=ds[idx[good,None]+[1,5]]
  cols.append(a)
 same=np.all(np.array(cols)==cols[0],axis=(0,2))
 tri=np.column_stack([j[same],cols[0][same]])
 assert (tri<end).all() and (np.diff(tri,axis=0)>np.timedelta64(0,'D')).all()
 return tri
def calendar630(axes,days,issues):
 tri=pairs(axes,issues,days[-1])
 ready=tri[:,2].searchsorted(days)
 prev=np.column_stack([ds.searchsorted(tri[:,0]).searchsorted(ds.searchsorted(days)-22) for ds,y in axes])
 opened=ready[:,None]-prev
 assert (opened>=0).all() and (opened<=17).all()
 marks=np.full((len(days),17,4),np.datetime64('NaT'),dtype='datetime64[D]')
 for arr,off,ok in [(np.broadcast_to(ready[:,None],prev.shape),0,opened>0),(prev,2,prev>0)]:
  marks[:,:,off:off+2][ok]=tri[arr[ok]-1][:,[0,2]]
 return tri,opened,prev,marks
def content(Y,F):
 r=Y/F
 l=(r-1)/(1+r)
 other=l[:,OTHERS].mean(2)
 m=other[:,:,0]
 i=((l[:,:,1]-other[:,:,1])-(l[:,:,0]-other[:,:,0]))*.25
 b=(Y>F)[:,OTHERS].astype(float)
 left,right=b[:,:,:,0],b[:,:,:,1]
 alt=np.roll(right,-1,axis=2)
 assert np.array_equal(right.sum(2),alt.sum(2))
 def score(x):return 4*((left*x).mean(2)-left.mean(2)*x.mean(2))
 out=np.stack([m,i,score(right),np.roll(m,-1,axis=1),np.roll(i,-1,axis=1),score(alt)],axis=2)
 assert np.isfinite(out).all() and (abs(out)<=1.).all()
 return out
def features(axes,days,issues,issued):
 tri,op,closed,marks=calendar630(axes,days,issues)
 loc=issues.searchsorted(tri[:,0]);assert np.array_equal(issues[loc],tri[:,0])
 y=np.stack([vals[d.searchsorted(tri[:,1:])] for d,vals in axes],axis=1)
 f=np.stack([issued[h][loc,:,1] for h in (1,5)],axis=-1)
 u=content(y,f)
 acc=np.concatenate((np.zeros((1,17,6)),np.cumsum(u,axis=0)),axis=0)
 ii=np.arange(17)
 before=acc[closed,ii];after=acc[op+closed,ii]
 meanP=before/np.maximum(closed,1)[:,:,None]
 meanO=(after-before)/np.maximum(op,1)[:,:,None]
 delta=np.where((op>0)[:,:,None],.5*(meanO-meanP),0.)
 final=np.zeros((len(days),17,3))
 if len(u):
  final=np.where(((closed>0)&(op>0))[:,:,None],.5*(u[closed-1,ii,:3]-meanP[:,:,:3]),0.)
 X=np.zeros((len(days),17,15))
 X[:,:,0]=op;X[:,:,1]=closed;X[:,:,2]=op/17
 X[:,:,3:12:3]=delta[:,:,:3]
 X[:,:,4:12:3]=delta[:,:,3:]
 X[:,:,5:12:3]=final
 X[:,:,12:]=meanO[:,:,:3]
 assert np.isfinite(X).all() and np.max(abs(X[:,:,2:]))<=1.+1.e-13
 return X,marks,tri
def column(r):
 if r=='A':return 2
 j='MIB'.index(r[0])
 return 12+j if r[1]=='E' else 3+3*j+'RLF'.index('R' if r[1]=='G' else r[1])
def labels(ax,days,h,X,path):
 ids=np.broadcast_to(np.arange(17),X.shape[:2])
 s,v,x,r=examples(ax,days,h,np.concatenate([X,ids[:,:,None]],axis=-1),path[:,:,1])
 ok=x[:,0]>0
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
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,16))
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
 assert F.shape[-1]==21 and np.isfinite(F).all() and (F>0).all()
 return F
