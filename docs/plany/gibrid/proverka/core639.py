"""K642. Independent mature weighted projection and one-dimensional convex solve."""
from core636 import *
RULES='B XP T P OR'.split()+[s+l for s in 'HAD' for l in 'RLEGUC']
def optimize(z,w,r):
 limit=.5/abs(z).max()
 def slope(t):
  return np.sum(w*z*(r-1/(1+t*z)))+22*t
 l,u=-limit,limit
 if slope(0.)==0:t=0.
 elif slope(l)>=0:t=l
 elif slope(u)<=0:t=u
 else:
  for _ in range(64):
   t=(l+u)/2
   g=slope(t)
   if g==0:l=u=t;break
   if g<0:l=t
   else:u=t
  t=(l+u)/2
 der=slope(t)
 err=max(0.,-der) if t==-limit else max(0.,der) if t==limit else abs(der)
 assert err<=1.e-9*(1+fsum(w*abs(z)*(r+2))+22*abs(t))
 assert np.max(abs(t*z))<=.5+1.e-15
 assert fsum(w*(r*t*z-np.log1p(t*z)))+11*t*t<=1.e-10
 return t,limit,err
def means(x,w):
 if not len(w):return np.zeros(x.shape[1])
 return np.where(np.ptp(x,axis=0)==0,x[0],np.sum(x*w[:,None],axis=0)/fsum(w))
def cols(rule):
 j='HAD'.index(rule[0])*3
 return j+{'E':2,'L':1}.get(rule[1],0),j+2
def solve(mem,c,key,params,cells):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,15))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 ds,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];ids=x[:,-1].astype(int)
 count=np.bincount(ids,minlength=17)
 mass=fsum(w)
 assert abs(mass-len(ds))<1e-10
 y=x[:,5:14]
 pooled=means(y,w)
 individual=np.zeros((17,9))
 for i,name in enumerate(NAMES):
  sub=ids==i;ws=w[sub]
  individual[i]=means(y[sub],ws)
  cells.append(dict(**key,ticker=name,count=count[i],weight=fsum(ws),**{'x'+str(l):val for l,val in enumerate(individual[i])}))
 result={}
 for rule in RULES[5:]:
  style=rule[1];p,q=cols(rule)
  mu=np.broadcast_to(pooled,(17,9)) if style=='G' else individual
  col=y[:,p];z=col-mu[ids,p]
  e=y[:,q]-mu[ids,q]
  denote=style not in 'EC'
  gamma=rms=theta=bound=kkt=scale=0.
  rank=len(ds)>=22 and (not denote or np.any(e!=0))
  if rank:
   if denote:
    gamma=np.sum(w*z*e)/np.sum(w*e*e)
    z-=gamma*e
    assert abs(fsum(w*z*e))<=1.e-10
   zeromeans=np.bincount(np.zeros_like(ids) if style=='G' else ids,weights=w*z)
   assert abs(zeromeans).max()<1.e-10
   sq=fsum(w*z*z)
   rms=np.sqrt(sq/mass)
   rank=np.ptp(z)>0 and sq>1.e-20*fsum(w*col*col)
   if rank:
    scale=1 if style=='U' else rms
    Z=z/scale
    if style!='U':assert abs(fsum(w*Z*Z)/mass-1.)<1.e-10
    theta,bound,kkt=optimize(Z,w,r)
  line=dict(**key,rule=rule,N=len(ds),last=str(v.max()) if len(v) else '',mass=mass,gamma=gamma,rms=rms,scale=scale,theta=theta,bound=bound,kkt=kkt,clipped=0,identified=int(rank))
  params.append(line)
  result[rule]=line,mu
 return result,count,individual
def predict(path,X,fitted,save=False):
 result,count,_=fitted
 ready=(X[:,:,2]>0)&(count>0)
 F=np.empty((*X.shape[:2],len(RULES)))
 F[:,:,:5]=path
 for k,rule in enumerate(RULES[5:],5):
  row,mu=result[rule];p,q=cols(rule)
  b=np.zeros_like(X[:,:,2])
  if row['identified']:
   z=(X[:,:,5+p]-mu[:,p])-row['gamma']*(X[:,:,5+q]-mu[:,q])
   b[ready]=row['theta']*(z[ready]/row['scale'])
   if save:row['clipped']=int((abs(b)>.5).sum())
  F[:,:,k]=path[:,:,1]/(1+np.clip(b,-.5,.5))
  assert np.array_equal(F[:,:,k][~ready],path[:,:,1][~ready])
 assert np.isfinite(F).all() and (F>0).all()
 return X,F
