"""K641. Paired seasonal references for the K640 impulse."""
from core637 import *
RULES='B XP T P OR C'.split()+[s+l for s in 'AIV' for l in 'RLEGU']
def packed(dates,personal,t,op,close,volume):
 r=grid(dates,personal,t,op,close)
 ii,j=np.where(np.isfinite(r))
 slots=dates[ii]+(600+10*j)*np.timedelta64(1,'m')
 rows=np.searchsorted(t,slots)
 assert (t[rows]==slots).all()
 v=np.full_like(r,np.nan)
 z=volume[rows]*close[rows]
 assert np.isfinite(z).all() and (z>=0).all()
 v[ii,j]=z
 return np.stack((r,v),axis=-1)
def inputs(days,dates,panel):
 x,prev=features(days,dates,panel[:,:,:,0])
 # previous K640 selection includes all donors, before seasonal filters
 old=x[:,:,2].astype(bool)
 x[:,:,0]=0;x[:,:,2:3]=0;x[:,:,5:]=0
 idx=dates.searchsorted(days)-1
 win=np.full((len(days),2),np.datetime64('NaT'),dtype='datetime64[D]')
 hist=idx>0
 win[hist]=np.column_stack((dates[np.maximum(idx[hist]-22,0)],dates[idx[hist]-1]))
 assert (win[hist,1]<prev[hist]).all()
 personal=np.zeros_like(old)
 for a in range(0,len(days),80):
  b=min(a+80,len(days))
  rows,owner=np.where(x[a:b,:,1]>0);rows+=a
  if not len(rows):continue
  d=idx[rows]
  assert (d>=0).all()
  ix,rev=np.unique(d,return_inverse=True)
  pv=np.zeros((len(ix),17,51,2))
  for j,u in enumerate(ix):
   past=panel[max(u-22,0):u]
   ok=np.isfinite(past[...,0])&(past[...,1]>0)
   cnt=ok.sum(0)
   tot=np.where(ok[...,None],abs(past),0).sum(0)
   np.divide(tot,cnt[...,None],out=pv[j],where=(cnt>=11)[...,None])
  k=x[rows,owner,1].astype(int)
  slots=k[:,None,None]+np.array([-1,0,1])
  names=np.arange(17)[None,:,None]
  cur=panel[d[:,None,None],names,slots]
  ready=(np.isfinite(cur[...,0])&(cur[...,1]>0)).all(-1)
  A=[];I=[];V=[]
  for lag in (0,25):
   avg=pv[rev[:,None,None],names,(slots+lag)%51]
   valid=(avg>0).all((-1,-2))
   ready&=valid
   def scale(p,q):
    return np.divide(p-q,p+q,out=np.zeros_like(p),where=(p+q)>0)
   p,q=avg[...,0],avg[...,1]
   r,v=np.nan_to_num(abs(cur[...,0])),np.nan_to_num(cur[...,1])
   A.append(scale(r,p)[:,:,1]);I.append(scale(r*q,v*p)[:,:,1]);V.append(scale(v,q))
  own=(np.arange(len(owner)),owner)
  indiv=ready[own]
  personal[rows,owner]=indiv
  ready[own]=False
  n=ready.sum(-1)
  x[rows,owner,0]=n
  use=indiv&(n>=8)&old[rows,owner]
  x[rows,owner,2]=use
  def peer(z):return np.where(ready,z,0.).sum(1)/np.maximum(1,n)
  def relative(z):return z[own]-peer(z)
  ans=[]
  for j in (0,1):
   dv=V[j][:,:,2]-V[j][:,:,0]
   ans.append([peer(A[j]),relative(I[j])/2,relative(dv)/4])
  ans.append([peer(V[0][:,:,1]),I[0][own],(V[0][:,:,2]-V[0][:,:,0])[own]/2])
  x[rows,owner,5:]=np.where(use[:,None],np.array(ans).T.reshape(len(rows),9),0.)
 assert np.isfinite(x).all() and (abs(x[:,:,5:])<=1+1.e-14).all()
 summary=dict(initial=int(old.sum()),active=int(x[:,:,2].sum()),short=int((old&(x[:,:,0]<8)).sum()),personal=int((old&~personal).sum()))
 return x,prev,win,summary
def raw(x):return np.concatenate([x[...,0:1]/16,x[...,5:14]],axis=-1)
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
