"""K686. Additions to my independent K685."""
from core682 import *
import core682 as prior682
def panel(raw):
 a=prior682.panel(raw)
 a.p=np.full(a.ok.shape,np.nan)
 for i in range(17):
  k=np.delete(np.arange(17),i)
  v=np.ascontiguousarray(a.sums[:,k]>0)
  assert np.array_equal(a.donors[:,i],(v*(1<<k)).sum(1))
  count=v.sum(1)
  good=count>=8
  z=np.where(v,a.z[:,k],0.)
  a.p[good,i]=np.ascontiguousarray(z)[good].sum(1)/count[good]
 assert np.isfinite(a.p[a.ok]).all()
 return a
def extra(mode,w,p,r,z):
 l,u,a=w.T
 if mode=='S':return p[:,None]
 if mode=='L':return (z-p)[:,None]
 if mode=='V':return (a*u)[:,None]
 if mode=='T':return (a*l)[:,None]
 if mode=='A':return w*r[:,None]
 raise ValueError(mode)
def augment(a,data,mode,rev=1):
 res=[]
 for i,t in enumerate(data):
  rank=rev*(2*np.arange(len(t.s))/(len(t.s)-1)-1)
  mat=extra(mode,t.d-t.mu,a.p[t.s,i],rank,t.d[:,2])
  res.append(SimpleNamespace(d=np.column_stack([t.d,mat]),mu=np.r_[t.mu,mat.mean(0)],base=t.base,y=t.y))
 return res
def features(a,cut,days,h,rev=1):
 data,ok=train(a,cut,h)
 idx=a.d.searchsorted(days)
 assert idx[0]>=cut
 X=np.zeros((len(days),17,19));attr=[]
 if ok:
  aug={j:augment(a,data,j,rev) for j in 'SLVTA'}
  beta={j:ridge(mat,tuple(range(len(mat[0].mu))),True) for j,mat in aug.items()}
  E=ridge(data,(2,),True)[1]
  C=ridge(data,(0,1,2),True)[1]
 for i,t in enumerate(data):
  use=a.ok[idx,i]&ok
  X[use,i,18]=1.
  slopes=np.zeros(5)
  if ok:
   slopes=np.r_[beta['S'][1][i,3],beta['V'][1][i,3],beta['A'][1][i,3:]]
   mu,tau,F=integrate(t,a.X[idx[use],i])
   dev=np.column_stack([mu,tau,a.z[idx[use],i]])-t.mu
   def project(w,b):return np.sum(np.ascontiguousarray(w)*b[None,:],axis=1)/t.base
   def design(mode,edge=1,alt=False):
    w=dev.copy()
    if alt:w[:,1]=F-t.mu[1]
    add=extra(mode,w,a.p[idx[use],i],np.full(len(w),edge*rev),a.z[idx[use],i])
    return np.column_stack([w,add-aug[mode][i].mu[3:]])
   for j,mode in enumerate('SVA'):
    pooled,B=beta[mode];b=B[i];u=design(mode)
    main=project(u,b)
    alt='LTA'[j]
    wrong=project(design(alt,-1),beta[alt][1][i])
    whole=project(u,pooled)
    fixed=project(design(mode,alt=True),b)
    sens=b[1]+(0. if j==0 else dev[:,2]*b[3] if j==1 else rev*b[4])
    assert (abs(main-fixed-sens*(tau-F)/t.base)<=1.e-9).all()
    X[use,i,6*j:6*j+6]=np.column_stack([main,wrong,project(dev[:,2:],E[i]),whole,fixed,project(dev,C[i])])
  attr.append(dict(ticker=NAMES[i],n=len(t.y),high=t.high,M=t.mu[0],W=t.mu[1],z=t.mu[2],Y=t.base,ready=int(sum(use)),**dict(zip('Sp Vu Al Au Aa'.split(),slopes))))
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
