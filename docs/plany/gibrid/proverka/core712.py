from core711 import *
from math import fsum
def state(ax,days,cut):
 short=[(d[d<cut],y[d<cut]) for d,y in ax]
 return short,present(short,days)
def pack(ax,s,end):
 short,X=state(ax,s,end)
 assert (s<end).all()
 v=labels(s,[d for d,y in short],end)
 dates=np.unique(np.concatenate([d for d,y in short]))
 q,m=lookup(short,dates)
 for k,h in enumerate(H):
  a,i=np.nonzero(~np.isnat(v[:,:,k]))
  u=v[a,i,k]
  assert ((s[a]<u)&(u<end)).all()
  z=event(q[dates.searchsorted(u)],m[dates.searchsorted(s[a])],i)
  for j,ch in enumerate(CH,1):
   yield h,ch,(a,i,u,X[a,i,j],z[:,j])
def fit(a,i,u,x,z):
 known=(x<2)&(z<2)
 a,i,u,x,z=(arr[known] for arr in (a,i,u,x,z))
 hist=np.bincount(4*i+2*x+z,minlength=68).reshape(17,2,2)
 cells=hist.sum(2);pos=hist[:,:,1]
 active=(cells.sum(1)>0).all() and min(len(np.unique(a)),len(np.unique(u)))>=22 and all(len(np.unique(u[t==j]))>=2 for t in (x,z) for j in (0,1))
 if active:
  q=float(pos.sum())/int(cells.sum())
  Q=(pos.sum(1)+22*q)/(cells.sum(1)+22)
  P=(pos+22*Q[:,None])/(cells+22)
  R=np.divide(pos,cells,out=np.repeat(Q[:,None],2,axis=1),where=cells>0)
 else:
  q=.5;Q=np.full(17,.5);P=np.full((17,2),.5);R=P.copy()
 pred=np.empty((17,3,3));pred[:]=Q[:,None,None]
 pred[:,:2,1]=P;pred[:,:2,2]=R
 assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
 return int(active),q,cells,pos,pred
def issue(pred,X):return pred[np.arange(17),X]
def bounds(z,g0,g1):
 return np.where(z==2,np.minimum(g0,g1),np.where(z,g1,g0)),np.where(z==2,np.maximum(g0,g1),np.where(z,g1,g0))
def gaps(z,F):
 values={}
 for c,r in zip('QPR',F.T):
  values[c]=bounds(z,r*r,(1-r)**2)
 for tag,(a,b) in zip(('QP','QR','RP'),((0,1),(0,2),(2,1))):
  x=F[:,a];y=F[:,b]
  g0=(x-y)*(x+y);g1=(x-y)*(x+y-2)
  values[tag]=bounds(z,g0,g1)
  if tag=='QP':
   worst=np.where(z!=2,z,(g1<g0).astype(int))
   price=(y-x)**2;linear=2*(worst-x)*(y-x)
   np.testing.assert_allclose(linear-price,values[tag][0],atol=2.e-15,rtol=0.)
 return values,price,linear
def shaF(F):return hashlib.sha256(np.asarray(F,dtype='<f8',order='C').tobytes()).hexdigest()
def blocks(ax,y):
 days=np.unique(np.concatenate([d for d,v in ax]))
 days=days[days>=np.datetime64('2015-01-01')]
 for period in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
  c=np.datetime64(period.start_time,'D')
  end=np.datetime64(period.end_time,'D')+1
  now=days[(days>=c)&(days<end)]
  train=days[days<c]
  fits={(h,ch):fit(*key) for h,ch,key in pack(ax,train,c)}
  X=present(ax,now)
  out={}
  for ix in [0,-1]:
   short,U=state(ax,now[[ix]],now[ix])
   np.testing.assert_equal(U,X[[ix]])
   for h,ch,key in pack(short,train,c):
    bank=fit(*key)
    for l,r in zip(bank,fits[h,ch]):np.testing.assert_equal(l,r)
    np.testing.assert_equal(issue(bank[-1],U[:,:,CH.index(ch)+1]),issue(fits[h,ch][-1],X[[ix],:,CH.index(ch)+1]))
  for (h,ch),bank in fits.items():
   xs=X[:,:,CH.index(ch)+1]
   F=issue(bank[-1],xs)
   out[h,ch]=(bank,F,shaF(F),xs)
  for h,ch,key in pack(ax,now,end):
   a,i,u,x,z=key
   bank,F,sha,xs=out[h,ch]
   np.testing.assert_equal(xs[a,i],x)
   yield str(period),h,ch,bank,F,sha,key,xs
