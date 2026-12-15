"""K672: predictable units and joint gamma/Bernoulli changepoints."""
from core668 import *
import core668
EXTRA='donors B B0 m m0 eS eV eA prev'.split()
def exposure(raw,end):
 d,x,steps=labels(raw,end)
 basis=np.full((len(d),17),np.nan)
 b0=np.empty(17);past=[]
 for j,name in enumerate(NAMES):
  sub=raw[(raw.ticker==name)&(raw.date<pd.Timestamp(end))].sort_values('date')
  pos=d.searchsorted(sub.date.to_numpy('datetime64[D]'))
  y=sub.rv.fillna(0).to_numpy()
  q=np.rint(y*1.e12).astype(np.int64)
  good=(y>0)&((name!='IRAO')|(d[pos]!=BAD))
  assert len(pos)>=22
  prev=np.full(len(pos)+1,np.nan)
  obs=np.lib.stride_tricks.sliding_window_view(good,22).all(1)
  prev[22:][obs]=np.lib.stride_tricks.sliding_window_view(q,22).sum(1)[obs]/22
  anchor=np.flatnonzero(obs)[0]+22
  assert d[pos[anchor-1]]<np.datetime64('2015-01-01')
  b0[j]=prev[anchor]
  assert b0[j]>0
  basis[:,j]=prev[pos.searchsorted(np.arange(len(d)))]
  past.append((pos,q,prev))
 ratios=basis/b0
 detail=np.full((len(d),17,9),-1.)
 for j,(at,labs) in enumerate(steps):
  if not len(at):continue
  ix=at[labs[:,0]>=0]
  r=np.delete(ratios[ix],j,axis=1)
  n=np.isfinite(r).sum(1)
  med=np.ones(len(ix))
  if (n>=8).any():med[n>=8]=np.nanmedian(r[n>=8],axis=1)
  assert (med>0).all()
  pos,q,prev=past[j]
  k=pos.searchsorted(ix)
  a=prev[k-1];known=np.isfinite(a)
  b=basis[ix,j]
  assert (b>0).all()
  denom=np.where(known,(21*a+q[k-1])/22,b)
  np.testing.assert_allclose((denom-b)[known],((q[k-23]-a)/22)[known],atol=2.e-15*b.max(),rtol=1.e-12)
  values=np.column_stack([n,b,np.full(len(ix),b0[j]),med,np.full(len(ix),med[0]),b/b0[j],b/(b0[j]*(med/med[0])),b/denom,known])
  assert np.isfinite(values).all() and (values[:,5:8]>0).all()
  detail[ix,j]=values
 return d,x,steps,detail
def scaled(rows,ex,endonly=False):
 n=len(rows)
 out=np.zeros((n,len(H),18))
 counts=np.vstack([np.zeros((1,2),int),np.cumsum(np.column_stack((rows[:,0]==1,rows[:,0]==0)),axis=0)])
 prefix=np.zeros((n+1,7))
 age=np.arange(1,n+1)
 reset=np.column_stack([np.tile(2/(age[:,None]+23),(1,4)),np.full((n,3),1/23)])
 logrun=np.column_stack([np.tile(np.log(survive(1,age[:,None]-1)),(1,4)),np.tile((age[:,None]-1)*np.log(22/23),(1,3))])
 fact=np.r_[0.,np.cumsum(np.log(np.arange(1,n+3,dtype=float)))]
 steps=np.array(H)+1;W=survive(age[:,None],steps)
 assert (W>0).all() and (W<=1).all()
 totals=np.zeros((n,4));evidence=np.zeros((n,4))
 for t in range(1,n+1):
  suff=counts[t]-counts[t-1::-1]
  pos,neg=suff.T;size=pos+neg
  ll=fact[pos]+fact[neg]-fact[size+1]
  if rows[t-1,1]>=0:
   z=rows[t-1,6]*np.r_[ex[t-1],1.]
   assert (z>0).all() and np.isfinite(z).all()
   evidence[:t]+=logdensity((pos[::-1]-1)[:,None],totals[:t],z)
   totals[:t]+=z
  joint=ll[:,None]+evidence[t-1::-1]
  logp=prefix[t-1::-1]+logrun[:t]+np.column_stack((joint,joint[:,:3]))
  peak=logp.max(0);mix=np.exp(logp-peak)
  logpost=logp-peak-np.log(mix.sum(0));wt=np.exp(logpost)
  assert (wt>0).all() and np.max(np.abs(wt.sum(0)-1))<=1.e-12
  prefix[t]=peak+np.log(np.sum(mix*reset[:t],axis=0))
  if (endonly and t<n) or rows[t-1,0]<0:continue
  delta=((pos+1)/(size+2))[:,None]*((1+totals[t-1::-1])/(1+pos[:,None]))-.5
  val=out[t-1].reshape(3,3,6)
  direct=np.einsum('ij,ik->jk',W[:t],wt[:,:4]*delta)
  val[:,:,0]=direct[:,:3]
  val[:,:,1]=direct[:,3,None]
  val[:,:,2]=(direct[:,3,None]+.5)*ex[t-1]-.5
  val[:,:,3]=np.log(ex[t-1])
  val[:,:,4]=((22/23)**steps[:,None])*(wt[:,4:]*delta[:,:3]).sum(0)
  val[:,:,5]=delta[-1,:3]
 assert np.isfinite(out).all()
 return out
def fullpath(raw,end,short=False):
 ds,x,steps,detail=exposure(raw,end)
 X=np.zeros((len(ds),17,3,19))
 n=np.zeros((len(ds),17,6),int)
 for j,(pos,labs) in enumerate(steps):
  if not len(pos):continue
  X[pos,j,:,:18]=scaled(labs,detail[pos,j,5:8],short)
  n[pos,j]=labs[:,:6]>=0
 n=np.cumsum(n,axis=0)
 X[x<0]=0
 X[:,:,:,18]=(x>=0)[:,:,None]
 return ds,x,n,X,detail
def cutpath(raw,days,f,verify=True):
 ds,x,n,X,detail=f
 idx=ds.searchsorted(days)-1
 assert (idx>=0).all() and (ds[idx]<days).all()
 if verify:
  for s,d in zip(days[[0,-1]],idx[[0,-1]]):
   sub=raw.loc[raw.date<pd.Timestamp(s)].copy()
   di,xi,ni,yi,det=fullpath(sub,s,True)
   for a,b in [(ds,di),(x,xi),(n,ni),(detail,det)]:np.testing.assert_array_equal(a[:d+1],b)
   np.testing.assert_array_equal(X[d],yi[-1])
 return ds[idx],x[idx],n[idx],{h:X[idx,:,i] for i,h in enumerate(H)}
