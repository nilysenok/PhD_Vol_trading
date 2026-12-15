from decimal import Decimal as Dec,getcontext
from itertools import accumulate
from core747 import rank,np,label,pd,H,NAMES
getcontext().prec=56
Z=Dec(0);one=Dec(1);scale=Dec('1e46')
rot=np.array([[((one if i<k else -Dec(k) if i==k else Z)/Dec(k*k+k).sqrt()) for k in range(1,17)] for i in range(17)],object)
transform=rot.T@np.roll(rot,1,axis=0)
marks='MVH';rules='B XP T P OR MI MS MO MN VI VS VO VN HI HS HO HN'.split()
def exact(x):return Dec.from_float(float(x))
def check(a,b,tol):
 d=np.abs(a-b)
 return int((d>tol).sum()),int((d>tol*np.abs(a)).sum()),int((d>tol*np.abs(b)).sum())
def solve(a,y):
 n=len(a)
 v=np.array(y,dtype=object,copy=True)
 L=np.full(a.shape,Z,dtype=object)
 for k in range(n):
  d=a[k:,k]-(L[k:,:k]@L[k,:k] if k else Z)
  assert d[0]>0
  L[k:,k]=d/d[0].sqrt()
  if k:v[k]-=L[k,:k]@v[:k]
  v[k]/=L[k,k]
 for k in reversed(range(n)):
  if k<n-1:v[k]-=L[k+1:,k]@v[k+1:]
  v[k]/=L[k,k]
 err=np.max(abs(a@v-y))
 assert err<Dec('1e-36')*(1+np.max(abs(y))),err
 return v,err
def lapQ(w):
 out=np.empty_like(rot)
 for i,row in enumerate(w):
  acc=list(accumulate(row))
  out[i]=[(acc[-1]*rot[i,k-1]-(acc[k-1]-k*row[k])*rot[0,k-1])/17 for k in range(1,17)]
 return out
def day(B,XP):
 x=np.array([(p-b)/(p+b) for b,p in zip(map(exact,B),map(exact,XP))])
 d=x*x;f=d*d
 l=sum(x);q=sum(d);h=sum(f)
 common=[l/17,q/17-(l/17)**2,h/(q*q) if q else Z]
 w=np.full((3,17,17),Z,object)
 for i in range(17):
  for j in range(i):
   a=(l-x[i]-x[j])/15;r=q-d[i]-d[j]
   if not r and any(t for k,t in enumerate(d) if k!=i and k!=j):
    rv=[t for k,t in enumerate(d) if k!=i and k!=j]
    r=sum(rv);z=(a,r/15-a*a,sum(t*t for t in rv)/(r*r))
   else:z=(a,r/15-a*a,(h-f[i]-f[j])/(r*r) if r else Z)
   w[:,i,j]=w[:,j,i]=[t-u for t,u in zip(z,common)]
 own=np.column_stack([rot,x-common[0],d-q/17])
 return [np.concatenate((own,v*rot,lapQ(m)),axis=1) for v,m in zip(common,w)]
def accumulate_day(acc,p,valid,r=None):
 n=int(np.sum(valid))
 if not n:return
 for k,f in enumerate(p):
  a=f[valid]
  if r is not None:acc[k].g+=(a.T@r)/n
  b=np.array([int((t*scale).to_integral_value()) for t in a.flat],object).reshape(a.shape)
  acc[k].parts.setdefault(n,np.zeros((50,50),object))[:]+=b.T@b
  acc[k].days+=1
class Bank:
 def __init__(self):
  self.parts={};self.g=np.full(50,Z,dtype=object);self.days=0
 def project(self):
  if not self.days:return (0,0,Z),None
  G=np.full((50,50),Z,object)
  for n,b in self.parts.items():G+=b/Dec(n)/(scale*scale)
  a=G.astype(float);r=rank(a[:34,:34]),rank(a)
  assert r==(34,50),r
  gamma,err=solve(G[:34,:34],G[:34,34:])
  K=G[34:,34:]-(G[34:,:34]@gamma)
  s2=K.trace()/(16*self.days)
  assert s2>Dec('1e-16')
  return (*r,s2),(gamma,K,err)
 def fit(self,proj):
  if not self.days:return None
  (_,_,s2),(g,K,err)=proj
  v=self.g[34:]-g.T@self.g[:34]
  eta,e=solve(K+np.eye(16,dtype=int)*s2*22,v)
  a=np.column_stack((eta,transform@eta))
  return np.vstack((-g@a,a)),(rot@eta)*s2.sqrt(),e
def step(table,model):
 if model is None:return np.full((17,4),Z,object),Z
 a=table@model[0]
 norms=[sum(x*x for x in v).sqrt() for v in a.T]
 L=min(*norms,Dec('.5'))
 if L<=Dec('1e-12'):return np.full((17,4),Z,object),Z
 a*=np.array([L/v for v in norms])
 assert max(abs(a.sum(0)))<Dec('1e-36')
 assert max(abs((a*a).sum(0)-L*L))<Dec('1e-45')
 return np.column_stack((a,-a)),L
