"""K622 open positions by personal session and target."""
from core618 import *
RULES="B XP T P OR F QR QK QC NR NK NC SR SK SC".split()
def openings(axes,days,path,h,version):
 start,hist,v=version[:3]
 ade=np.zeros((len(days),17,3));cnt=np.empty(17,int)
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(days)
  n=idx-idx[0]
  st=hist[idx-start[i],:,i].T
  xp,orig,f=path[:,i,1],path[:,i,2],path[:,i,4]
  np.testing.assert_allclose(np.exp(logf(st,v[i],h+1)),xp,rtol=1.e-14,atol=0)
  b=np.log(orig/xp)
  cnt[i]=sum(np.minimum(n,h))
  for age in range(1,h+1):
   t=n>=age
   j=days.searchsorted(ds[idx[t]-age])
   assert (days[j]<days[t]).all()
   k=h+1-age
   x=np.stack((xp[j],np.exp(logf(st[:,t],v[i],k)),np.exp(logf(st[:,t],v[i],k+1))),axis=1)
   ade[t,i]+=b[j,None]*(x/f[j,None]-1)
 return ade,cnt
def model(path,ade):
 a,d,e=ade.transpose(2,0,1)
 b=np.log(path[:,:,2]/path[:,:,1])
 def relative(x):return x-(x.sum(1,keepdims=True)-x)/16
 cols=[a]
 for base,wrong in ((d,e),(d-a,e-a),(relative(d-a),relative(e-a))):
  cols.extend([base,wrong,np.roll(base,-1,axis=1)])
 return g(b[:,:,None]*np.stack(cols,axis=2))
def examples(axes,days,h,X,base):
 out=[]
 for i,(ds,y) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  ok=y[ids[h:]]>=0
  s=ds[ids[:-h][ok]];v=ds[ids[h:][ok]]
  k=days.searchsorted(s)
  out.append((s,v,X[k,i],y[ids[h:][ok]]/base[k,i]))
 return tuple(map(np.concatenate,zip(*out)))
def solve(mem,c,tag,params):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,10))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 t,ix,n=np.unique(s,return_inverse=True,return_counts=True)
 beta=np.zeros(10)
 for j,rule in enumerate(RULES[5:]):
  b,rank,grad=optimize(x[:,j:j+1],r,1/n[ix],len(t)>=22)
  beta[j]=b[0]
  if len(t)>=22:
   err=abs(22*b[0]+fsum(x[:,j]*(1-r*np.exp(-b[0]*x[:,j]))/n[ix]))
   assert err<=1.e-9
  params.append(dict(**tag,rule=rule,n=len(r),dates=len(t),last=str(v.max()) if len(r) else '',beta=b[0],grad=grad))
 return beta
def calibrated(path,x,beta):
 F=np.concatenate([path,path[:,:,[4]]*np.exp(x*beta)],axis=2)
 assert F.shape[-1]==15 and np.isfinite(F).all() and (F>0).all()
 return F
