"""K689. Own conditional pass-through with three distribution summaries."""
from core683 import *
import core683 as prev
def state(p,m):
 p=np.ascontiguousarray(p);m=np.ascontiguousarray(m)
 early=np.cumsum(m,axis=-1)-m
 late=np.cumsum(m[:,::-1],axis=-1)[:,::-1]-m
 a=(p*p).sum(1);b=(m*m).sum(1)
 g=np.column_stack([2*np.minimum(p,m).sum(1)-1,(p*(late-early)).sum(1),(a-b)/(a+b)])
 assert np.isfinite(g).all() and (abs(g)<=1+1.e-12).all()
 return g
def profiles(a):
 g=np.full(a.ok.shape+(3,),np.nan)
 if len(a.q)<22:return g
 q=np.lib.stride_tricks.sliding_window_view(a.q,22,axis=0)
 p=np.ascontiguousarray(q)/np.maximum(a.sums[22:,:,None],1)
 p[a.sums[22:]==0]=0.
 for i in range(17):
  k=np.delete(np.arange(17),i)
  rows=a.ok[22:,i]
  donors=a.sums[22:][rows][:,k]>0
  n=donors.sum(1)
  assert (n>=8).all() and (a.sums[22:,i][rows]>0).all()
  m=np.ascontiguousarray(p[rows][:,k]).sum(1)/n[:,None]
  assert (abs(m.sum(1)-1.)<1.e-12).all()
  g[22:,i][rows]=state(p[rows,i],m)
 return g
def panel(raw):
 a=prev.panel(raw)
 a.g=profiles(a)
 return a
def expanded(t,g):
 mu=g.mean() if len(g) else 0.
 prod=(g-mu)[:,None]*(t.d-t.mu)
 means=prod.mean(0) if len(g) else np.zeros(3)
 return SimpleNamespace(d=np.column_stack([t.d,g,prod]),mu=np.r_[t.mu,mu,means],base=t.base,y=t.y)
def features(a,cut,days,h):
 data,ok=train(a,cut,h)
 idx=a.d.searchsorted(days)
 assert idx[0]>=cut
 X=np.zeros((len(days),17,19));attr=[]
 design=[[expanded(t,a.g[t.s,i,j]) for i,t in enumerate(data)] for j in range(3)]
 ok=ok and all(np.ptp(s.d[:,3])>1.e-12 for group in design for s in group)
 if ok:
  beta=[ridge(t,tuple(range(7)),True) for t in design]
  linear=[ridge(t,tuple(range(4)),True)[1] for t in design]
  vintage=augment(a,data,'A')
  E=ridge(vintage,tuple(range(6)),True)[1]
  C=ridge(data,(0,1,2),True)[1]
 for i,t in enumerate(data):
  use=a.ok[idx,i]&ok
  X[use,i,18]=1.
  row=dict(ticker=NAMES[i],n=len(t.y),ready=int(use.sum()))
  for j,label in enumerate('SVA'):
   group=design[j][i];g=group.d[:,3]
   z=beta[j][1][i,[4,5,6,3]] if ok else np.zeros(4)
   row.update(dict(zip([label+x for x in ['mean','min','max','M','W','z','direct']],[group.mu[3],g.min() if len(g) else 0.,g.max() if len(g) else 0.,*z])))
  if ok:
   mu,tau,F=integrate(t,a.X[idx[use],i])
   dev=np.column_stack([mu,tau,a.z[idx[use],i]])-t.mu
   def project(w,b):return np.sum(np.ascontiguousarray(w)*b[None,:],axis=1)/t.base
   drift=project(np.column_stack([dev,dev-vintage[i].mu[3:]]),E[i])
   const=project(dev,C[i])
   for j in range(3):
    means=design[j][i].mu
    g=a.g[idx[use],i,j]-means[3]
    def J(w):return np.column_stack([w,g,w*g[:,None]-means[4:]])
    d=J(dev)
    pooled,B=beta[j];b=B[i]
    main=project(d,b);simple=project(d[:,:4],linear[j][i])
    alt=dev.copy();alt[:,1]=F-t.mu[1]
    fixed=project(J(alt),b)
    assert (abs(main-fixed-(tau-F)*(b[1]+g*b[5])/t.base)<=1.e-9).all()
    X[use,i,6*j:6*j+6]=np.column_stack([main,simple,drift,project(d,pooled),fixed,const])
  attr.append(row)
 for j in (2,5):
  for k in (6,12):np.testing.assert_equal(X[:,:,j],X[:,:,j+k])
 assert np.isfinite(X).all()
 return X,attr,data,ok
def check(raw,a,days,h):
 cut=a.d.searchsorted(days[0]);X,g,b,ok=features(a,cut,days,h)
 for j in [0,len(days)-1]:
  sub=panel(raw[raw.date<pd.Timestamp(days[j])])
  assert len(sub.d)==a.d.searchsorted(days[j])
  Y,p,r,active=features(sub,cut,days[j:j+1],h)
  assert ok==active
  np.testing.assert_equal(X[j],Y[0])
  for v,w,i,l in zip(g,p,b,r):
   for k in v:
    if k!='ready':assert v[k]==w[k],(v,w,k)
   for k in ('s','v','x','d','y'):np.testing.assert_equal(getattr(i,k),getattr(l,k))
 return X,g,ok
