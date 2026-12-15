"""K619. Independent reconstruction of attribution over earlier immutable issues."""
from core614 import *
RULES="B XP M I T F E P U SR SC WR WC JR JC".split()
def direct(prior,trans,c,meta,params):
 days,v,X,Y,w,q,at,_=assembled(prior,trans,c)
 b,rank,grad=optimize(X,Y,w,min(len(days),len(at))>=22)
 params.append(dict(**meta,n=len(v),dates=len(days),pairs=len(at),rank=rank,grad=grad,last=str(v.max()) if len(v) else '',last_pair=str(at.max()) if len(at) else '',**dict(zip(['b'+str(k) for k in range(6)],b))))
 return b
def logistic(x):return np.exp(-np.logaddexp(0.,-x))
def attribution(q,A):
 u=q/A
 d=u[1:3]
 e=u[3]-d[::-1]
 p=np.exp(u-u.max());p/=p.sum()
 s=logistic(.5*(d+e));w=logistic(np.minimum(d,e));j=p[1:3]+p[3]
 z=np.array([logistic(d),logistic(e),[.5]*2,[logistic(u[3])]*2,s,s[::-1],w,w[::-1],j,j[::-1]])
 return d,e,p,z
def combine(X,base,B,b,archive2,c,tag,weights):
 dates=[s for s,v,a in archive2]
 assert len(set(dates))==len(dates) and all(s<v<c for s,v,a in archive2)
 q=np.array([fsum(g[j] for s,v,g in archive2) for j in range(4)])
 scale=np.hypot.reduce([1.]+[max(abs(g)) for s,v,g in archive2])
 d,e,p,z=attribution(q,scale)
 active=len(dates)>=22
 if not active:z.fill(0.)
 weights.append(dict(**tag,dates=len(dates),last=str(max(v for s,v,g in archive2)) if dates else '',A=scale,diff=max(abs(z[4]-z[8])),**{'q'+str(j):v for j,v in enumerate(q)},**{'p'+str(j):v for j,v in enumerate(p)},**{'d'+str(j):v for j,v in enumerate(d)},**{'e'+str(j):v for j,v in enumerate(e)},**{r+a:z[j,k] for j,r in enumerate(RULES[5:]) for k,a in enumerate('mi')}))
 Y=base*np.exp(np.einsum('tni,i->tn',X[:,:,1:],b))
 log=np.log(Y/base)
 mean=log.mean(axis=1,keepdims=True)
 indiv=log-mean
 output=np.stack([B,base,base*np.exp(mean),base*np.exp(indiv),Y]+[base*np.exp(a*mean+r*indiv) for a,r in z],axis=2)
 assert np.isfinite(output).all() and (output>0).all()
 np.testing.assert_array_equal(output[X[:,:,0]==0,1:],np.repeat(base[X[:,:,0]==0,None],14,axis=1))
 return output
def mature(axes,days,h,X,F,tag,history):
 mask=np.zeros(X.shape[:2],bool)
 Y=np.zeros_like(mask,dtype=float);tp=np.full(mask.shape,np.datetime64('NaT'),dtype='datetime64[D]')
 for i,(ds,obs) in enumerate(axes):
  ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
  row=days.searchsorted(ds[ids[:-h]])
  Y[row,i]=obs[ids[h:]]
  tp[row,i]=ds[ids[h:]]
 mask=(Y>0)&(X[:,:,0]>0)
 out=[]
 for k in np.flatnonzero(mask.any(1)):
  ok=mask[k];f=F[k,ok,1:5]
  z=Y[k,ok,None]/f
  L=z-1-np.log(z)
  delta=L[:,[0]]-L
  ab=(z[:,1]-z[:,0])*(z[:,2]/z[:,0]-1)
  gap=delta[:,1]+delta[:,2]-delta[:,3]-ab
  assert max(abs(gap)/(1+np.max(z,axis=1)))<1.e-12
  g=delta.mean(axis=0)
  v=tp[k,ok].max()
  assert days[k]<v<=days[-1]
  history.append(dict(**tag,s=str(days[k]),v=str(v),n=ok.sum(),error=max(abs(gap)),M=g[1],I=g[2],T=g[3]))
  out.append((days[k],v,g))
 return out
