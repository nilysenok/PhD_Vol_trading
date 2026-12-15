"""K640. Independent leave-one-out triple selection on the fixed 51-slot grid."""
from core636 import *
RULES='B XP T P OR C'.split()+[s+l for s in 'MIR' for l in 'RLEGU']
def T(x,y):
 d=x*x+y*y
 return np.divide(2*x*y,d,out=np.zeros_like(d,dtype=float),where=d!=0)
def stats(panel):
 assert panel.shape[1:]==(17,51)
 present=np.isfinite(panel)
 def others(z):return z.sum(1,keepdims=True)-z
 isvalid=present&(others(present)>=8)
 base=(isvalid.sum(2)>=24)&(isvalid[:,:,1:]&isvalid[:,:,:-1]).any(2)
 nonzero=present&(panel!=0)
 base&=(isvalid&nonzero).any(2)&(isvalid&(others(nonzero)>0)).any(2)
 triple=present[:,:,1:-1]&present[:,:,:-2]&present[:,:,2:]
 n=others(triple)
 bars=np.nan_to_num(panel)
 sign=np.sign(bars)
 def score(start):return others(sign[:,:,start:start+49]*triple)
 s=score(1)
 absolute=np.where(n>=8,abs(s),0.)
 peak=absolute.argmax(2)
 r,i=np.indices(peak.shape)
 valid=absolute[r,i,peak]>0
 used=valid&base&triple[r,i,peak]
 out=np.zeros((*used.shape,14))
 out[:,:,0]=(n>=8).sum(2)
 out[:,:,1]=np.where(valid,peak+1,-1)
 out[:,:,2]=used
 out[:,:,3]=np.where(valid,n[r,i,peak],0)
 S=out[:,:,4]=np.where(valid,s[r,i,peak],0.)
 t=bars[r,i,peak+1]
 direction=np.sign(S);a=direction*np.sign(t)
 for j,offset in enumerate((2,0)):
  side=score(offset)[r,i,peak]
  v=bars[r,i,peak+offset]
  out[:,:,5+j]=np.where(used,-T(S,side),0.)
  out[:,:,8+j]=np.where(used,(1-a)*direction*np.sign(v)/2,0.)
  out[:,:,11+j]=np.where(used&(a==1),-T(t,v),0.)
 out[:,:,7::3]=abs(out[:,:,5::3])
 assert (abs(out[:,:,5:])<=1+1.e-14).all() and np.isfinite(out).all()
 return out
def features(days,dates,panel):
 assert len(dates)==len(panel)
 idx=dates.searchsorted(days)-1
 prev=np.full(days.shape,np.datetime64('NaT'),dtype='datetime64[D]')
 ok=idx>=0
 prev[ok]=dates[idx[ok]]
 assert (prev[ok]<days[ok]).all()
 x=np.zeros((len(days),17,14));x[:,:,1]=-1
 x[ok]=stats(panel[idx[ok]])
 return x,prev
def signcounts(days,dates,panel,x):
 j,i=np.where(x[:,:,2]>0)
 day=dates.searchsorted(days[j])-1
 k=x[j,i,1].astype(int)
 a=np.sign(panel[day,i,k])*np.sign(x[j,i,4])
 d=dict(active=len(i),opposite=int(sum(a==-1)),flat=int(sum(a==0)),same=int(sum(a==1)))
 assert d['active']==d['opposite']+d['flat']+d['same']
 return d
def raw(x):return np.concatenate([x[...,0:1]/49,x[...,5:14]],axis=-1)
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
