"""K611 independent fixed-strip reconstruction. No access to live data."""
from core597 import grid,gains,axis,base,replay,logf,forecast,solve,H,NAMES,g
from math import fsum,log
import numpy as np
COL=['W']+[a+b for a in 'DAT' for b in 'xye ro'.replace(' ','')]
DES={a+b:[COL.index(i) for i in ['W']+(['Dx'] if a=='T' else [])+[a+i for i in z]] for a in 'DAT' for b,z in zip('RMEIOJZ',['x','y','e','r','o','ro',''])}
RULES=['B','XP',*DES]
FIELDS=['r','o','m','lag','tu','te']
def strip(st,v):
 line=np.array([np.exp(logf(st,v,k)) for k in range(1,25)])
 return np.stack((line[:-1].mean(0),line[1:].mean(0),np.log(line[22]/line[0])),axis=-1)
def compose(q,uv,t):
 d,e,u=q;U,V=uv.T
 r=2*log(u/e);o=log(U[2]/V[1]);m=log(U[2]/U[1]);lag=2*log(e/d)-log(U[1]/V[0])
 z=np.array([r-o,r-m,lag,r,o])
 features=np.r_[g(t[2]),g(z),g(abs(z)),g(z)*g(t[[2,2,1,2,2]])]
 return features,[r,o,m,lag,t[2],t[1]]
def signals(axes,c,dates,pan):
 first,hist,v,dd,_=replay(axes,c)
 shape=len(dates),len(axes)
 B=np.empty(shape);xp=np.empty(shape+(3,));t=np.empty(shape,int)
 X=np.zeros(shape+(16,));info=np.zeros(shape+(6,));mask=np.zeros(shape,int)
 trio=np.zeros(shape+(3,),int)
 position=np.zeros((len(dd),len(axes)),int)-8
 path=np.zeros(position.shape+(3,))
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(dates)
  assert min(idx)>=3
  trio[:,i]=dd.searchsorted(ds[idx[:,None]+np.arange(-3,0)])
  ix=idx-first[i]
  state=hist[np.maximum(ix,0),:,i].T
  B[:,i],t[:,i]=np.array([base(y[:a]) for a in idx]).T
  for j,h in enumerate(H):xp[:,i,j]=np.where(ix>=0,forecast(state,v[i],h),B[:,i])
  good=np.flatnonzero((y>0)&(ds>=c)&(np.arange(len(ds))>=first[i]))
  where=dd.searchsorted(ds[good])
  position[where,i]=good
  path[where,i]=strip(hist[good-first[i]+1,:,i].T,v[i])
 closes={k:float(row[-1]) for k,row in pan.items() if k>=c and k<dates[-1] and len(row)==51 and (row>0).all() and np.isfinite(row).all()}
 for j,s in enumerate(dates):
  for i,t3 in enumerate(trio[j]):
   d,e,u=dd[t3]
   assert d<e<u<s
   if not (d in closes and e in closes and u in closes):continue
   p=position[t3]
   use=(p[0]>=0)&(p[1]==p[0]+1)&(p[2]==p[0]+2)
   if not use[i]:continue
   use[i]=False
   mask[j,i]=sum(1<<int(b) for b in np.flatnonzero(use))
   if use.sum()<12:continue
   uv=path[t3][:,use,:2].mean(1)
   X[j,i],info[j,i]=compose([closes[k] for k in (d,e,u)],uv,path[t3,i,2])
 ready=np.array([bin(int(a)).count('1')>=12 for a in mask.ravel()]).reshape(shape)
 return X,mask,xp,B,t,dd[trio],info,ready
def archive(axes,dates,pack,h):
 X,mask,xp,B,t,trio,info,ready=pack
 result=[]
 for i,(d,y) in enumerate(axes):
  ids=d.searchsorted(dates);j=np.flatnonzero((ids+h<len(d))&ready[:,i])
  rows=j[(d[ids[j]]==dates[j])&(y[ids[j]+h]>=0)]
  v=d[ids[rows]+h]
  assert (dates[rows].astype('datetime64[M]').astype(int)//3==v.astype('datetime64[M]').astype(int)//3).all()
  result.append((X[rows,i],y[ids[rows]+h]/xp[rows,i,H.index(h)],v,dates[rows]))
 return result
def trained(out,h,meta,c,store):
 coeff=np.zeros((len(NAMES),len(DES),16))
 for i,name in enumerate(NAMES):
  data=[x[i] for x in out[h]]
  features,levels,ends,starts=[np.concatenate(a) for a in zip(*data)]
  n=len(levels);last=str(ends[-1]) if n else None
  assert n==len(ends) and (starts<ends).all() and (ends<c).all() and (np.diff(ends)>np.timedelta64(0,'D')).all()
  for j,key in enumerate(DES):
   b,rank,norm=solve(features[:,DES[key]],levels)
   coeff[i,j,DES[key]]=b
   if store is not None:
    store.append(dict(**meta,h=h,ticker=name,rule=key,n=n,last=last,rank=rank,grad=norm if n>=22 else 0.,**{'b'+str(k):b[k] if k<len(b) else np.nan for k in range(4)}))
 return coeff
def prediction(X,xp,B,beta):
 score=np.einsum('tni,nmi->tnm',X,beta)
 F=xp[:,:,None]*np.exp(score)
 assert np.isfinite(F).all() and (F>0).all()
 return np.concatenate([B[:,:,None],xp[:,:,None],F],axis=2)
