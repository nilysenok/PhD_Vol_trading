from core746 import label,H,NAMES,pd,np
from scipy.linalg import eigh,helmert
from scipy.linalg.blas import dsyrk
I,J=np.triu_indices(17,1)
names=np.arange(17)
rest=np.stack([names[(names!=i)&(names!=j)] for i,j in zip(I,J)])
others=np.stack([names[names!=i] for i in names])
A=np.eye(17)[I]-np.eye(17)[J]
Q=helmert(17).T
D0=Q[I]-Q[J]
def signals(x):
 m=x.mean(-1)
 v=((x-m[...,None])**2).mean(-1)
 a=(x*x).sum(-1)
 h=np.divide((x**4).sum(-1),a*a,out=np.zeros_like(a),where=a>0)
 return np.stack((m,v,h),-1)
def exclusion(x):
 z=signals(x[rest]);market=signals(x);m,v=market[:2]
 single=signals(x[others])
 np.testing.assert_allclose(single[:,0],m-(x-m)/16,atol=1.e-13,rtol=0.)
 np.testing.assert_allclose(single[:,1],17*v/16-17*(x-m)**2/256,atol=1.e-13,rtol=0.)
 sums=np.stack([np.sum(x**k)-x[I]**k-x[J]**k for k in (1,2,4)])
 np.testing.assert_allclose(z[:,0],sums[0]/15,atol=1.e-13,rtol=0.)
 np.testing.assert_allclose(z[:,1],sums[1]/15-(sums[0]/15)**2,atol=1.e-13,rtol=0.)
 use=sums[1]>1.e-3*(x*x).sum()
 np.testing.assert_allclose(z[use,2],sums[2,use]/sums[1,use]**2,atol=1.e-10,rtol=0.)
 return market,z,int((~x[rest].any(1)).sum())
def project(z):
 raw=z[:,None]*D0
 w=np.zeros((17,17));w[I,J]=z;w[J,I]=z
 key=(w.sum(1)[:,None]*Q-np.einsum('ij,jk->ik',w,Q))/17
 return raw,key,key[I]-key[J]
def gram(x):
 g=dsyrk(1.,x,trans=1)
 return g+np.triu(g,1).T
def spec(g):
 d,r=eigh(g,driver='evd')
 return d,r,d>1.e-10*max(1.,d[-1])
def rank(g):return int(spec(g)[2].sum())
def extremes(g,t):
 d,r,ok=spec(g)
 if not ok.any():return 0.,0.
 u=r[:,ok]/np.sqrt(d[ok])
 a=eigh(np.einsum('ij,ik,kl->jl',u,t,u),eigvals_only=True)
 assert a.min()>-1.e-9 and a.max()<1+1.e-9
 return a[0],a[-1]
class Bank:
 def __init__(self):
  self.both=np.zeros(136,int);self.v=[[] for i in I]
  self.days=self.full=0
  self.G=np.zeros((3,2,50,50))
 def sync(self,train,v):
  both=train[I]&train[J]
  self.both+=both
  sync=both&(v[I]==v[J])
  self.days+=int(sync.any());self.full+=int(sync.all())
  for j in np.flatnonzero(sync):self.v[j].append(v[I[j]])
  return sync
 def gather(self,train,v,x,market,acts):
  use=self.sync(train,v)
  if not use.any():return
  design=np.column_stack([D0,x[I]-x[J],x[I]**2-x[J]**2])
  for j,(r,_,t) in enumerate(acts):
   left=np.column_stack([design,market[j]*D0])
   for k,y in enumerate([r,t]):
    a=np.column_stack([left,y])[use]
    self.G[j,k]+=gram(a)/len(a)
def ranks(g):
 a,b=g
 ids=np.r_[0:18,34:50]
 return dict(rank18=rank(a[:18,:18]),rank34=rank(a[:34,:34]),raw34=rank(a[np.ix_(ids,ids)]),raw50=rank(a),proj34=rank(b[np.ix_(ids,ids)]),proj50=rank(b))
def current(x):
 sizes=np.zeros((3,2,16,16));resid=np.zeros(3);zero=0
 for a in x:
  _,z,n=exclusion(a);zero+=n
  for j,b in enumerate(z.T):
   r,_,p=project(b)
   sizes[j,0]+=gram(r);sizes[j,1]+=gram(p)
   resid[j]+=np.sum((r-p)**2)
 for g,s in zip(sizes,resid):
  total=g[0].trace();kept=g[1].trace()
  assert abs(total-s-kept)<1.e-12*(1+total)
  low,high=extremes(*g)
  yield dict(zero=zero,energy=total,residual=s,ratio=s/total if total else 0.,lower=low,upper=high)
