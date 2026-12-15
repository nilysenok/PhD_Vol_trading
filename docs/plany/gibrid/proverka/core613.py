"""K616 own fixed-node innovations, calendar gate before regressions."""
from core612 import signals,H,NAMES,gains,axis,g,optimize,decode,gate,center,archive,fsum
from core596 import replay,logf
import numpy as np
RULES=['B','XP']+[a+b for a in 'NPR' for b in 'RFLCUG']
def calendar(axes,dates):
 live=np.ones(len(dates),bool)
 for d,y in axes:
  ix=d.searchsorted(dates)
  assert min(ix)>=6
  prior=ix[:,None]+np.arange(-6,0)
  live&=(y[prior]>0).all(1)&(d[prior[:,0]]>=dates[0])
  if d is axes[0][0]:ref=d[prior]
  else:live&=(d[prior]==ref).all(1)
 return live
def support(axes,dates,h):
 ready=calendar(axes,dates);out=[]
 for ds,y in axes:
  ix=np.flatnonzero((ds>=dates[0])&(ds<=dates[-1]))
  for k,v in zip(ix[:-h],ix[h:]):
   j=dates.searchsorted(ds[k])
   if ready[j] and y[v]>=0:out.append((dates[j],y[v]>0))
 return len({s for s,p in out}),len(out),sum(int(p) for s,p in out),len({s for s,p in out if p})
def channels(x):
 p=x.cumsum(0)
 den=abs(x).sum(0)
 coherence=np.divide(p[-1],den,out=np.zeros_like(den),where=den>1.e-12)
 first=(abs(p)>=abs(p).max(0)-1.e-12).argmax(0)
 peak=np.take_along_axis(p,first[None],axis=0)[0]
 return np.stack((x[-1],coherence,peak-p[-1]),axis=-1)
def features(axes,dates,pack):
 first,hist,v,dd,_=replay(axes,dates[0])
 xp=pack[1]
 out=np.zeros((len(dates),17,14,3))
 win=[('NaT','NaT')]*len(dates)
 # Independent of the personal-axis test in calendar: use union of observed past dates.
 I=dd.searchsorted(dates)[:,None]+np.arange(-6,0)
 six=dd[I]
 flags=six[:,0]>=dates[0]
 st=np.zeros((6,5,len(dates),17));last=np.zeros((len(dates),17))
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(six)
  ok=(idx[:,-1]<len(ds))&(idx[:,0]>=first[i])
  idx=idx.clip(max=len(ds)-1)
  ok&=(ds[idx]==six).all(1)&(y[idx]>0).all(1)
  flags&=ok
  st[:,:,ok,i]=hist[idx[ok]-first[i]+1,:,i].transpose(1,2,0)
  last[ok,i]=y[idx[ok,-1]]
 np.testing.assert_array_equal(flags,calendar(axes,dates))
 for j in np.flatnonzero(flags):
  win[j]=str(six[j,0]),str(six[j,-1])
  block=st[:,:,j]
  levels=np.array([logf(a,v,6-k) for k,a in enumerate(block)])
  x=np.diff(levels,axis=0)
  np.testing.assert_allclose(x.sum(0),levels[-1]-levels[0],rtol=0,atol=1.e-13)
  alt=np.array([logf(b,v,1)-logf(a,v,2) for a,b in zip(block,block[1:])])
  np.testing.assert_array_equal(x[-1],alt[-1])
  k=channels(x);kp=channels(alt);kp[:,0]=x[0]
  slope=levels[-1]-logf(block[-1],v,23)
  b=np.log(last[j])-logf(block[-2],v,1)
  u=xp[j];out[j,:,0,:]=1
  out[j,:,1,:]=center(g(np.log(u/u.mean(0))))
  out[j,:,2:5,:]=center(g(np.stack([slope,b,x.sum(0)],axis=1)))[:,:,None]
  out[j,:,5:,:]=center(g(np.stack([k,abs(k),kp],axis=-1).reshape(17,9)))[:,:,None]
  for l,h in enumerate(H):np.testing.assert_allclose(u[:,l],np.exp(logf(block[-1],v,h+1)),rtol=1.e-14)
 return out,win
def regressors(X,rule,donor):
 k='NPR'.index(rule[0])*3+5
 z=rule[1]
 if z=='L':return X[...,1:5]
 if z=='F':return X[...,[1,2,3,4,k+1]]
 v=donor[...,k] if z=='C' else X[...,k+2*int(z=='U')]
 keys=[1,2,3,k+1] if z=='G' else [1,2,3,4,k+1]
 return np.concatenate([X[...,keys],v[...,None]],axis=-1)
def train(rows,c,meta,params):
 if rows:
  s,v,x,y,peer=map(np.asarray,zip(*rows))
  assert (s<v).all() and (v<c).all()
 else:
  s=v=np.array([],dtype='datetime64[D]');x=peer=np.empty((0,14));y=np.empty(0)
 distinct,idx,n=np.unique(s,return_inverse=True,return_counts=True)
 w=1/n[idx]
 beta={}
 for rule in RULES[2:]:
  b,rank,err=optimize(regressors(x,rule,peer),y,w,len(n)>=22);beta[rule]=b
  if params is not None:params.append(dict(**meta,rule=rule,n=len(y),dates=len(n),last=str(v.max()) if len(v) else '',rank=rank,grad=err,**{'b'+str(k):b[k] if k<len(b) else 0. for k in range(6)}))
 return beta
def forecast(X,xp,B,beta):
 peer=np.roll(X,-1,axis=1)
 return np.stack([B,xp]+[xp*np.exp(np.einsum('tni,i->tn',regressors(X,r,peer),beta[r])) for r in RULES[2:]],axis=-1)
