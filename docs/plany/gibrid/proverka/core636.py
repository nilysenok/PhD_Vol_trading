"""K639. Regular grid with explicit availability, no stale prices."""
from core631 import *
from core592 import BAD
RULES='B XP T P OR C'.split()+[s+l for s in 'HAD' for l in 'RLEGU']
def grid(dates,personal,t,op,close):
 # Exact timestamp match, on the union of S01 prior dates.
 cols=dates[:,None]+(600+10*np.arange(51))*np.timedelta64(1,'m')
 j=np.searchsorted(t,cols)
 assert (np.diff(t)>np.timedelta64(0,'s')).all()
 exists=j<len(t)
 exists[exists]=t[j[exists]]==cols[exists]
 exists &= np.isin(dates,personal)[:,None] & (dates[:,None]!=BAD)
 exists[exists]=(op[j[exists]]>0)&(close[j[exists]]>0)
 answer=np.full(cols.shape,np.nan)
 answer[exists]=np.log(close[j[exists]]/op[j[exists]])
 assert np.isfinite(answer[exists]).all()
 return answer
def stats(panel):
 assert panel.shape[1:]==(17,51)
 present=np.isfinite(panel)
 out=np.zeros((len(panel),17,14))
 for i,left in enumerate(OTHERS):
  # Sum only over the other 16, avoiding cancellation when their energy is zero.
  n=present[:,left].sum(axis=1)
  group=panel[:,left]
  q=np.nan_to_num(group)
  k=present[:,i]&(n>=8)
  m=np.where(k,q.sum(axis=1)/np.maximum(n,1),0.)
  e=np.where(k,np.square(q).sum(axis=1)/np.maximum(n,1),0.)
  c=(n*m*m-e)/np.maximum(1,n-1)
  r=np.where(k,panel[:,i],0.)
  count=k.sum(1);pairs=(k[:,1:]&k[:,:-1]).sum(1)
  E=e.sum(1);V=np.square(r).sum(1)
  ok=(count>=24)&(pairs>0)&(E>0)&(V>0)
  out[:,i,:5]=np.column_stack([count,pairs,ok,E,V])
  z=E[ok,None]
  v=e[ok]/z;u=c[ok]/z;b=m[ok]/np.sqrt(z);a=r[ok]/np.sqrt(V[ok,None])
  def h(x):
   centered=x-k[ok]*x.sum(1,keepdims=True)/count[ok,None]
   return np.square(centered).sum(1)
  def dot(x,y):return (x*y).sum(1)
  def lag(l,sign):return .5*(dot(b[:,:-l],a[:,l:])+sign*dot(a[:,:-l],b[:,l:]))
  out[ok,i,5:]=np.column_stack([h(u),h(v),u.sum(1),dot(a*a,b*b),dot(a*a,np.roll(b*b,-25,axis=1)),dot(a,b)**2,lag(1,-1),lag(2,-1),lag(1,1)])
 assert np.isfinite(out).all() and np.max(np.abs(out[:,:,5:]),initial=0.)<=1+1.e-13
 return out
def features(days,dates,panel):
 assert len(dates)==len(panel)
 idx=dates.searchsorted(days)-1
 prev=np.full(days.shape,np.datetime64('NaT'),dtype='datetime64[D]')
 ok=idx>=0
 prev[ok]=dates[idx[ok]]
 assert (prev[ok]<days[ok]).all()
 x=np.zeros((len(days),17,14));x[ok]=stats(panel[idx[ok]])
 return x,prev
def labels(ax,days,h,X,path):
 ids=np.broadcast_to(np.arange(17),X.shape[:2])
 s,v,x,r=examples(ax,days,h,np.concatenate([X,ids[:,:,None]],axis=-1),path[:,:,1])
 ok=x[:,2]>0
 return s[ok],v[ok],x[ok],r[ok]
def raw(x):return np.concatenate([x[...,0:1]/51,x[...,5:14]],axis=-1)
def project(values,means,known):
 center=(values-means)/2
 parts=[center[...,0]]
 for j in (1,4,7):
  parts.extend([center[...,j],center[...,j+1],center[...,j+2],center[...,j],values[...,j]/2])
 return np.where(known[...,None],np.stack(parts,axis=-1),0.)
def solve(mem,c,key,params,cells):
 if mem:s,v,x,r=map(np.concatenate,zip(*mem))
 else:s=v=np.array([],dtype='datetime64[D]');r=np.zeros(0);x=np.empty((0,15))
 assert (s<v).all() and (v<c).all() and np.isfinite(r).all() and (r>=0).all()
 ds,j,n=np.unique(s,return_counts=True,return_inverse=True)
 w=1/n[j];ids=x[:,-1].astype(int)
 count=np.zeros(17,int);means=np.zeros((17,10))
 for i in range(17):
  mask=ids==i
  ws=w[mask];tot=fsum(ws)
  rows=raw(x[mask])
  if len(ws):
   means[i]=[fsum(ws*r0)/tot if np.ptp(r0)>0 else r0[0] for r0 in rows.T]
   assert np.max(abs(np.einsum('i,ij->j',ws,(rows-means[i])/2)))<=1.e-10
  count[i]=len(rows)
  cells.append(dict(**key,ticker=NAMES[i],count=len(rows),weight=tot,**{'x'+str(l):val for l,val in enumerate(means[i])}))
 arr=project(raw(x),means[ids],count[ids]>0)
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
 x=X.copy()
 arr=project(raw(x),means,(count>0)&(x[:,:,2]>0))
 series=[]
 for idx,r in enumerate(RULES[5:]):
  b=beta[r]
  scale=b[0] if r.endswith('G') else (b[0]+b[1:])/np.sqrt(2.)
  den=1.+arr[:,:,idx]*scale
  assert den.min()>=.5-1.e-13 and den.max()<=1.5+1.e-13
  series.append(path[:,:,1]/den)
 F=np.concatenate([path,np.stack(series,axis=-1)],axis=-1)
 assert F.shape[-1]==21 and np.isfinite(F).all() and (F>0).all()
 return x,F
