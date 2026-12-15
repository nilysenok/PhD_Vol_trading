"""K688. Independent support on frozen designs from K686 and K687."""
from core683 import *
import core684 as inf
import core683 as prev
def shrink(lo,hi):return np.maximum(lo,0.)+np.minimum(hi,0.)
def bound(v,z):
 assert (abs(z)<=abs(v)+1.e-9).all() and (np.sign(v)*z>=-1.e-9).all()
def dot(f,b):return np.sum(np.ascontiguousarray(f)*b[None,:],axis=1)
def box(f,lo,hi):
 a=f*lo;b=f*hi
 return shrink(np.minimum(a,b).sum(1),np.maximum(a,b).sum(1))
def support(f,b,paths):
 v=dot(f,b)
 p=np.einsum('tk,sk->ts',np.ascontiguousarray(paths),np.ascontiguousarray(f),optimize=False)
 q=shrink(np.minimum(v,p.min(0)),np.maximum(v,p.max(0)))
 bound(v,q)
 return v,q
def peers(L,b,x,y,log):
 # Directly stack the 16 remaining systems, then remove each date.
 H=L-inf.ID
 idx=np.array([np.delete(np.arange(17),i) for i in range(17)])
 C=H[idx].mean(1)+inf.ID
 g=b[idx].mean(1)
 cc=inf.solve(C,g,'peer',log)
 xx=x[...,None]*x[...,None,:];xy=x*y[...,None]
 Hrem=C-(xx.sum(1,keepdims=True)-xx)/16.
 brem=g-(xy.sum(1,keepdims=True)-xy)/16.
 alt=inf.solve(Hrem,brem,'peer_minus',log)
 return cc,alt
def fitted(a,cut,h,data):
 _,x,y,v=inf.design(a,cut,h)
 log={};cache=inf.initial(x,y,log)
 L,b,_,_,_,old=cache
 aug=augment(a,data,'A')
 _,beta=ridge(aug,tuple(range(6)),True)
 assert (abs(old-beta)<=1.e-9*(1+abs(beta))).all()
 S,_,A,_=inf.paths(x,y,cache,log)
 c,alt=peers(L,b,x,y,log)
 solo=inf.solve(L,b,'solo',log)
 j=inf.solve(L,22*c,'j',log)
 J=inf.solve(L,22*alt,'J',log)
 return aug,beta,S,A,solo,j,J
def features(a,cut,days,h):
 data,ok=train(a,cut,h)
 idx=a.d.searchsorted(days)
 assert idx[0]>=cut
 X=np.zeros((len(days),17,19));attr=[]
 if ok:aug,beta,S,A,solo,j,J=fitted(a,cut,h,data)
 for i,t in enumerate(data):
  use=a.ok[idx,i]&ok
  X[use,i,18]=1.
  row=dict(ticker=NAMES[i],n=len(t.y),ready=int(use.sum()),Szero=0,Vzero=0,Azero=0,Vbefore=0.,Vafter=0.,Abefore=0.,Aafter=0.)
  if ok:
   b=beta[i];d=b[3:]
   def bounds(Z):
    mat=Z[:,i,3:]
    return np.minimum(mat.min(0),d),np.maximum(mat.max(0),d)
   lo,hi=bounds(A);qs=shrink(lo,hi);ql=shrink(*bounds(S))
   bound(d,qs);bound(d,ql)
   row['Szero']=int((abs(qs)<=1.e-12).sum())
   mu,tau,F=integrate(t,a.X[idx[use],i])
   def project(w):
    dev=np.column_stack([mu,w,a.z[idx[use],i]])-t.mu
    f=np.column_stack([dev,dev-aug[i].mu[3:]])
    z=f[:,3:]
    C=dot(f,b)
    drift,V=support(z,d,A[:,i,3:])
    vl=box(z,lo,hi);bound(V,vl)
    G=C-drift
    personal=dot(f,solo[i])
    orig,r=support(f,j[i],J[:,i])
    return G+dot(z,qs),G+V,personal+r,G+dot(z,ql),G+vl,personal+orig,C-.5*drift,G,personal+orig*.5,personal,C,drift,V,orig,r
   sr,vr,ar,sl,vl,al,e,g,ae,ag,c,d0,d1,j0,j1=project(tau)
   su,vu,au=project(F)[:3]
   X[use,i,:18]=np.column_stack([sr,sl,e,g,su,c,vr,vl,e,g,vu,c,ar,al,ae,ag,au,c])/t.base
   for mode,before,after in [('V',d0,d1),('A',j0,j1)]:
    row[mode+'zero']=int((abs(after)<=1.e-12).sum())
    if len(before):row[mode+'before']=abs(before).mean();row[mode+'after']=abs(after).mean()
  attr.append(row)
 for j,k in ((2,8),(3,9),(5,11),(5,17)):np.testing.assert_equal(X[:,:,j],X[:,:,k])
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
    if k in ('ticker','n','Szero'):assert v[k]==w[k],(v,w,k)
   for k in ('s','v','x','d','y'):np.testing.assert_equal(getattr(i,k),getattr(l,k))
 return X,g,ok
