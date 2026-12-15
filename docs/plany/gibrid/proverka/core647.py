"""K650. Delayed activity and a constrained incremental forecast."""
from core646 import *
import core646
RULES='B XP T P OR'.split()+[s+l for s in 'DQF' for l in 'RLEGUC']
stages=dict(R=(0,2),L=(0,3),E=(0,None),G=(None,2),U=(0,4),C=(1,2))
def flags(R):
 x,y=R[:,:,:50:2],R[:,:,1:50:2]
 present=np.isfinite(x)
 state=np.stack([present&~np.isfinite(y),present&(y==0.),(x==0.)&np.isfinite(y)&(y!=0.)],axis=3)
 assert np.all(state.sum(3)<=1)
 k=state.sum(1,keepdims=True)-state
 ans=np.stack([(k*k).mean(2)/256,k.mean(2)/16],axis=-1)
 np.testing.assert_allclose((16*ans[...,0]-ans[...,1])/15,(k*(k-1)).mean(2)/240,atol=1.e-15)
 return ans.reshape(len(R),17,6)
def query(days,dates,obs):
 Y,d,W,N=core646.query(days,dates,obs)
 D=flags(obs[dates.searchsorted(d)])
 return np.concatenate([D,Y[:,:,[26,27,29]],Y[:,:,32:38].all(2,keepdims=True)],2),d,W,N
def check(days,dates,obs):
 a=query(days,dates,obs)
 for n in [1,len(days)]:
  cut=dates<days[n-1]
  b=query(days[:n],dates[cut],obs[cut])
  for x,y in zip((a[0][:n],a[1][:n],*a[2:]),b):np.testing.assert_array_equal(x,y)
 return a
def ready(X,j):return X[:,:,9]>0
def cols(j):return [2*j,2*j+1,6,7,8]
def pairs_for(axes,days,X,j,h,xp=None,positive=False):
 ok=ready(X,j);train=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  init=ids[:-h];end=ids[h:]
  s=ds[init];v=ds[end];u=days.searchsorted(s)
  assert (ds[init+h]==v).all() and (days[u]==s).all()
  use=ok[u,i]&((y[end]>0) if positive else (y[end]>=0))
  r=np.zeros(len(u)) if xp is None else y[end]/xp[u,i]
  train.append((s[use],v[use],X[u[use],i][:,cols(j)],r[use]))
 return train
def prepare2(mem,j):
 seq=pool([x[j] for x in mem])
 counts=np.array([len(z[0]) for z in seq])
 centers=np.zeros((17,5));ranges=np.zeros_like(centers)
 dates=[];targets=[];names=[];ratio=[];values=[]
 for i,(s,v,x,r) in enumerate(seq):
  if not len(s):continue
  centers[i]=[fsum(col)/len(col) for col in x.T]
  ranges[i]=np.ptp(x,axis=0)
  dates.extend(s);targets.extend(v);names.extend([i]*len(s));ratio.extend(r);values.extend(x-centers[i])
 return counts,centers,ranges,np.array(dates,'datetime64[D]'),np.array(targets,'datetime64[D]'),np.array(names,int),np.array(ratio),np.array(values).reshape(-1,5)
def mask(data,mode):
 n,c,g,s,v,i,r,x=data
 active=(g[:,[k for k in stages[mode] if k is not None]]>1.e-12).all(1)
 dates,q,counts=np.unique(s[active[i]],return_inverse=True,return_counts=True)
 return active,dates,1/counts[q]
def distance(x,a,b):
 p,q=x[:,a],x[:,b]
 lp=np.sqrt(fsum(p*p));lq=np.sqrt(fsum(q*q))
 return abs(fsum(p*q))/(lp*lq) if min(lp,lq)>1.e-12 else 1.
def second(x,w,r,b):
 u=x*(1-2*abs(b))
 def grad(q):return np.sum(w*u*(r-1/(1+b+q*u)))+22*q
 cap=.5/max(abs(x))
 if grad(0.)==0:t=0.
 elif grad(cap)<=0.:t=cap
 elif grad(-cap)>=0.:t=-cap
 else:
  l,h=-cap,cap
  for _ in range(64):
   t=(l+h)/2;g=grad(t)
   if g==0:l=h=t;break
   if g<0:l=t
   else:h=t
  t=(l+h)/2
 kkt=max(-grad(t),0) if t==-cap else max(grad(t),0) if t==cap else abs(grad(t))
 assert kkt<=1.e-9 and max(abs(b+t*u))<=.5+1.e-15
 assert fsum(w*(r*(t*u)-np.log1p(t*u/(1+b))))+11*t*t<=1.e-10
 return t,kkt
def regress(mem,c):
 params={}
 for j,t in enumerate('DQF'):
  data=prepare2(mem,j)
  n,centers,ranges,s,v,i,r,x=data
  assert (s<v).all() and (v<c).all() and (r>=0).all()
  for mode,(a,b) in stages.items():
   act,days,w=mask(data,mode)
   q=dict(n=n,active=act,days=len(days),center=np.zeros((17,2)),scale=np.zeros(2),theta=np.zeros(2),kkt=np.zeros(2))
   values=x[act[i]];target=r[act[i]]
   step=np.zeros_like(target)
   for l,index in enumerate([a,b]):
    if index is None:continue
    q['center'][:,l]=centers[:,index]
    if len(days)<22:continue
    raw=values[:,index]
    scale=np.sqrt(fsum(w*raw**2)/len(days));q['scale'][l]=scale
    z=raw/scale
    if l:
     q['theta'][1],q['kkt'][1]=second(z,w,target,step)
    else:
     theta,_,err=optimize(z,w,target)
     q['theta'][0]=theta;q['kkt'][0]=err
     step=np.clip(theta*z,-.5,.5)
   params[t+mode]=q
 return params
def forecasts(path,X,fit):
 F=np.empty((*X.shape[:2],23));F[:,:,:5]=path
 clips={}
 for j,t in enumerate('DQF'):
  for mode,st in stages.items():
   rule=t+mode;q=fit[rule]
   shifts=np.zeros((*X.shape[:2],2))
   if q['days']>=22:
    for l,index in enumerate(st):
     if index is None:continue
     z=(X[:,:,cols(j)[index]]-q['center'][:,l])/q['scale'][l]
     shifts[:,:,l]=np.where(q['active']&ready(X,j),z*q['theta'][l],0.)
   clips[rule]=(abs(shifts)>.5).sum(0)
   b,m=np.moveaxis(np.clip(shifts,-.5,.5),2,0)
   increment=m*(1-2*abs(b))
   assert np.max(abs(b+increment))<=.5+1.e-15
   F[:,:,RULES.index(rule)]=path[:,:,1]/(1+b+increment)
 assert np.isfinite(F).all() and (F>0).all()
 for r in ['QG','FG']:np.testing.assert_array_equal(F[:,:,RULES.index('DG')],F[:,:,RULES.index(r)])
 return F,clips
