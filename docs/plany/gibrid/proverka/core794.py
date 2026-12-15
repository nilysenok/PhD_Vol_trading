from core791 import masks,center,dot,np,optimum
W=np.array([2.,8.])
reg=np.diag(22*W)
def personal(z,rho,d,ix,v):
 m=z.mean(0);x=z-m
 total,t=masks(d,ix,v)
 A=np.stack([total(u*(1-rho)) for u in x.T],axis=1)
 K=np.einsum('ni,nj->ij',x,x)+reg
 return np.unique(t),A,K,(m,x,rho,total)
def avg(bank,exclude=None):
 data=[v for i,v in bank.items() if i!=exclude]
 if len(data)<9:return np.zeros(2),np.zeros(2)
 dates=np.unique(np.concatenate([v[0] for v in data]))
 z=np.zeros((1+len(dates),2));k=np.zeros((2,2))
 for d,a,h,_ in data:
  w=np.broadcast_to(a[0],z.shape).copy()
  w[1+dates.searchsorted(d)]=a[1:]
  z+=w;k+=h
 a=z/len(data);k/=len(data)
 return optimum(a,k)[0],optimum(a[:1],k)[0]
def q(t,a,k):return dot(a,t).min()-dot(t,np.sum(k*t,axis=1))
def mix(a,k,u,l):
 b=q(l,a,k);v=q(u,a,k)
 if b<=1.e-12:return 0.,u
 alpha=b/(b+max(0.,v));r=(1-alpha)*u+alpha*l
 assert q(r,a,k)>=(1-alpha)*v+alpha*b-1e-10
 return alpha,r
def vectors(bank,i,common):
 d,a,k,data=bank[i]
 u=optimum(a,k)[0];n=optimum(a,k+reg)[0]
 o,p=avg(bank,i)
 l=optimum(a+44*W*o,k+reg)[0];f=optimum(a+44*W*p,k+reg)[0]
 for src,dst in [(o,l),(p,f)]:
  if not np.any(src):np.testing.assert_equal(dst,n)
 alpha,r=mix(a,k,u,l)
 if not alpha:np.testing.assert_equal(u,r)
 m,x,rho,total=data
 out=[]
 for t in (u,n,common,o,p,l,f,r):
  b=dot(x,t);budget=dot(t,t*W)
  assert budget<=.25+1e-12 and max(abs(b))<=.5+1e-12
  lower=q(t,a,k);gain=total(np.log1p(b)-rho*b).min()
  assert gain>=lower+22*budget-1.e-10
  out.append((t,lower,gain,budget))
 assert min(out[0][1],out[-1][1])>=-1.e-10
 return m,out,alpha
