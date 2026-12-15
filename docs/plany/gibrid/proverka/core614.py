"""K617 independent joint and projected continuation."""
from core612 import signals,H,NAMES,gains,axis,g,optimize,decode,gate,center,archive,fsum
from core596 import replay,logf
import numpy as np
RULES=['B','XP','Y']+[a+b for a in 'JMI' for b in 'RFUOZ']
def calendar(axes,dates):
 live=np.ones(len(dates),bool);now=live.copy()
 ref=axes[0][0][axes[0][0].searchsorted(dates)-1]
 for d,y in axes:
  ix=d.searchsorted(dates)
  assert min(ix)>0
  live&=(y[ix-1]>0)&(d[ix-1]>=dates[0])&(d[ix-1]==ref)
  a=ix.clip(max=len(d)-1)
  now&=(d[a]==dates)&(y[a]>0)
 return live,live&now
def support(axes,dates,h):
 ready,pairs=calendar(axes,dates);out=[]
 for ds,y in axes:
  ix=np.flatnonzero((ds>=dates[0])&(ds<=dates[-1]))
  for k,v in zip(ix[:-h],ix[h:]):
   j=dates.searchsorted(ds[k])
   if ready[j] and y[v]>=0:out.append((dates[j],y[v]>0))
 return len({s for s,p in out}),len(out),int(pairs.sum()),len({s for s,p in out if p})
def level(st,old,y,v,k):
 l=logf(st,v,k);long=logf(st,v,23)
 a=logf(st,v,1)-long
 b=np.log(y)-logf(old,v,1)
 vec=np.column_stack([center(l),center(a),center(b),np.broadcast_to([a.mean(),b.mean(),l.mean()-long.mean()],(17,3))])
 return l,g(vec)
def features(axes,dates,pack,pair=False):
 first,hist,v,dd,_=replay(axes,dates[0])
 out=np.zeros((len(dates),17,7,3))
 win=['NaT']*len(dates)
 previous=dd[dd.searchsorted(dates)-1]
 valid=previous>=dates[0]
 st=np.zeros((3,5,len(dates),17));last=np.zeros((len(dates),17));current=last.copy()
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(dates)-1
  assert (idx>=first[i]).all()
  ok=(ds[idx]==previous)&(y[idx]>0)
  valid&=ok
  st[0,:,:,i]=hist[idx-first[i],:,i].T
  st[1,:,:,i]=hist[idx-first[i]+1,:,i].T
  last[:,i]=y[idx]
  if pair:
   cand=np.flatnonzero(idx+1<len(ds))
   use=cand[(ds[idx[cand]+1]==dates[cand])&(y[idx[cand]+1]>0)]
   st[2,:,use,i]=hist[idx[use]-first[i]+2,:,i]
   current[use,i]=y[idx[use]+1]
 ready,pairs=calendar(axes,dates)
 np.testing.assert_array_equal(valid,ready)
 if pair:np.testing.assert_array_equal(pairs,valid&(current>0).all(1))
 results=[];marks=[]
 for j in np.flatnonzero(valid):
  win[j]=str(previous[j]);old,now,new=st[:,:,j]
  rows=[]
  for m,h in enumerate(H):
   l,x=level(now,old,last[j],v,h+1)
   out[j,:,0,m]=1;out[j,:,1:,m]=x
   assert np.allclose(np.exp(l),pack[1][j,:,m],rtol=1.e-14,atol=0.)
   if pair and pairs[j]:
    lf,xf=level(new,now,current[j],v,h)
    lu,xu=level(new,now,current[j],v,h+1)
    rows.append(np.column_stack([lf-l,x-xf,lu-l,x-xu]))
  if rows:results.append(np.stack(rows,axis=2));marks.append(dates[j])
 q=np.stack(results) if results else np.empty((0,17,14,3))
 return out,win,q,np.array(marks,dtype='datetime64[D]')
def project(x,key):
 if key=='J':return x
 avg=np.broadcast_to(x.mean(axis=1,keepdims=True),x.shape)
 return avg if key=='M' else x-avg
def assembled(direct,pairs,c):
 if direct:
  s,v,x,y,_=map(np.asarray,zip(*direct))
  assert (s<v).all() and (v<c).all()
  x=x[:,1:]
 else:
  s=v=np.array([],dtype='datetime64[D]');x=np.empty((0,6));y=np.empty(0)
 dates,ix,count=np.unique(s,return_inverse=True,return_counts=True)
 w=1/count[ix]
 q,at,orig=map(np.concatenate,zip(*pairs))
 assert len(set(at))==len(at) and (at<c).all()
 return dates,v,x,y,w,q,at,orig
def rows_for(d,rule):
 dates,v,x,y,w,q,at,orig=d
 if rule=='Y':return x,y,w
 a,b=rule
 if b=='U':u=q[:,:,7:]
 else:
  u=q[:,:,:7].copy()
  if b=='F':u[:,:,1:]=orig
  if b=='Z':u[:,:,0]=0
 u=project(u,a).reshape(-1,7)
 f=u[:,1:];z=np.exp(u[:,0]);p=np.full(len(z),1/17)
 if b=='O':return f,z,p
 return np.vstack([x,f]),np.r_[y,z],np.r_[w,p]
def train(direct,pairs,c,meta,params):
 d=assembled(direct,pairs,c)
 dates,v,x,y,w,q,at,orig=d
 beta={}
 for rule in RULES[2:]:
  a,r,wt=rows_for(d,rule)
  b,rank,err=optimize(a,r,wt,min(len(dates),len(at))>=22);beta[rule]=b
  if params is not None:
   stat=np.nan
   if len(at) and (rule=='Y' or rule.endswith('R')):
    dif=q[:,:,0]-np.einsum('tni,i->tn',q[:,:,1:7],b)
    stat=np.mean(np.expm1(dif)-dif)
   params.append(dict(**meta,rule=rule,n=len(v),dates=len(dates),pairs=len(at),last=str(v.max()) if len(v) else '',last_pair=str(at.max()) if len(at) else '',rank=rank,grad=err,consistency=stat,**{'b'+str(k):b[k] for k in range(6)}))
 return beta
def forecast(X,xp,B,beta):
 return np.stack([B,xp]+[xp*np.exp(np.einsum('tni,i->tn',X[:,:,1:],beta[r])) for r in RULES[2:]],axis=-1)
