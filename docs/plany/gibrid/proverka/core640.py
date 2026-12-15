"""K643. Independent cross-sectional map on unfiltred morning availability."""
from core639 import *
import core636
def labels(ax,days,h,X,path):
 return (*core636.labels(ax,days,h,X,path),days.copy(),X.copy())
def design(X,count,mu,gamma):
 w=(X[:,:,2]>0)&(count[None,:]>0)
 n=w.sum(1)
 w=w&(n[:,None]>1)
 r,c=np.where(w)
 dest=np.roll(c,-1)
 if len(c):
  start=np.flatnonzero(np.r_[True,np.diff(r)!=0])
  dest[np.r_[start[1:]-1,len(r)-1]]=c[start]
 def average(z):return np.where(w,z,0.).sum(1,keepdims=True)/np.maximum(1,n[:,None])
 def D(z):return z-average(z)
 z=X[:,:,5:]-mu
 out={}
 for j,t in enumerate('HAD'):
  x=z[:,:,3*j];e=z[:,:,3*j+2];u=x-gamma[t]*e
  a=D(z[:,:,5]) if j==0 else D(e)
  v=average(u)*a if j==0 else D(u)
  rot=np.zeros_like(v)
  rot[r,c]=v[r,dest]
  for k,y in zip('RLEGUC',[v,rot,average(x)*a if j==0 else D(x),u,v,a]):
   val=np.where(w,y,0.)
   if k!='G':assert (abs(val.sum(1))<=1.e-10).all()
   out[t+k]=val
 return out,n
def solve(mem,c,key,params,cells):
 if mem:s,v,x,r,days,X=map(np.concatenate,zip(*mem))
 else:
  s=v=days=np.array([],dtype='datetime64[D]');r=np.zeros(0)
  x=np.empty((0,15));X=np.zeros((0,17,14))
 assert (s<v).all() and (v<c).all() and (days<c).all()
 assert (np.diff(days)>np.timedelta64(0,'D')).all()
 ds,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];ids=x[:,-1].astype(int)
 count=np.bincount(ids,minlength=17)
 mass=fsum(w)
 assert abs(mass-len(ds))<1e-10
 y=x[:,5:14];mu=np.zeros((17,9))
 for i,name in enumerate(NAMES):
  sub=ids==i;ws=w[sub];mu[i]=means(y[sub],ws)
  cells.append(dict(**key,ticker=name,count=count[i],weight=fsum(ws),**{'x'+str(l):val for l,val in enumerate(mu[i])}))
 pos=days.searchsorted(s)
 assert np.array_equal(days[pos],s) and np.array_equal(X[pos,ids],x[:,:14])
 gamma={};supported={}
 def enough(z,reference):return len(ds)>=22 and np.ptp(z)>0 and fsum(w*z*z)>1.e-20*fsum(w*reference*reference)
 for t in 'HAD':
  p,q=cols(t+'R')
  a=y[:,p]-mu[ids,p]
  e=y[:,q]-mu[ids,q]
  ok=len(ds)>=22 and np.any(e!=0)
  gamma[t]=fsum(w*e*a)/fsum(w*e*e) if ok else 0.
  b=a-gamma[t]*e
  assert abs(fsum(w*e*b))<=1.e-10
  assert (abs(np.bincount(ids,weights=w*b))<=1.e-10).all()
  supported[t]=ok and enough(b,y[:,p])
 zall,_=design(X,count,mu,gamma)
 result={}
 for rule in RULES[5:]:
  t,k=rule;p,q=cols(t+'R')
  ref=y[:,(5 if t=='H' else q) if k=='C' else p]
  z=zall[rule][pos,ids]
  ok=(k in 'CE' or supported[t]) and enough(z,ref)
  rms=np.sqrt(fsum(w*z*z)/mass) if mass else 0.
  scale=theta=bound=kkt=0.
  if ok:
   scale=1 if k=='U' else rms
   Z=z/scale
   if k!='U':assert abs(fsum(w*Z*Z)/mass-1.)<1.e-10
   theta,bound,kkt=optimize(Z,w,r)
  line=dict(**key,rule=rule,N=len(ds),last=str(v.max()) if len(v) else '',mass=mass,gamma=0. if k in 'CE' else gamma[t],rms=rms,scale=scale,theta=theta,bound=bound,kkt=kkt,clipped=0,identified=int(ok),small=0,reduced=0,imbalance=0.)
  params.append(line);result[rule]=line
 return result,count,mu,gamma
def restrict(b,style):
 limit=abs(b).max(1)
 if style=='G':return np.clip(b,-.5,.5)
 assert (abs(b.sum(1))<=1.e-10).all()
 limited=b/np.maximum(1.,2.*limit[:,None])
 assert (abs(limited.sum(1))<=1.e-10).all()
 return limited
def predict(path,X,fitted,save=False):
 result,count,mu,gamma=fitted
 zall,n=design(X,count,mu,gamma)
 F=np.empty((*X.shape[:2],len(RULES)))
 F[:,:,:5]=path
 for k,rule in enumerate(RULES[5:],5):
  row=result[rule]
  b=zall[rule]/row['scale']*row['theta'] if row['identified'] else np.zeros(X.shape[:2])
  clipped=restrict(b,rule[1])
  if save:
   row.update(small=int((n<2).sum()),clipped=int((abs(b)>.5).sum()),reduced=int((abs(b)>.5).any(1).sum()),imbalance=abs(clipped.sum(1)).max(initial=0.))
  F[:,:,k]=path[:,:,1]/(1+clipped)
  assert (F[n<2,:,k]==path[n<2,:,1]).all()
 assert np.isfinite(F).all() and (F>0).all()
 return X,F
