from core783 import np,graph,solve,warm,U,NAMES
P17=np.eye(17)-1/17
rules='B XP T P OR F0 L0'.split()+[k+'_'+v for k in 'UVWK' for v in 'FCRPSDZ']
def mul(x,y):
 return np.einsum('...ij,...j->...i',x,y)
def noise(t,h,d):
 t=t-t[0];k=h+2
 z=np.zeros((t[-1]+1+2*k,d.shape[1]))
 z[t+k]=d-d.mean(0)
 cs=z.cumsum(0);u=cs[k:]-cs[:-k]
 return np.einsum('ij,ik->jk',u,u)/k
def cap(c,d,v):
 if abs(c)>=.25:return 0.
 a=np.r_[d,v];a=a[a!=0]
 return min([1.,*((np.sign(a)*.25-c)/a)])
def fit(x,r0,t,h,i,j,m):
 n=len(t);E=n*(n-1)//2-len(i)
 w=n/(2*E)
 def incid(a,b):
  a=a-a.mean(0);b=b-b.mean(0)
  prod=np.einsum('ij,ik->ijk',a,b)
  out=prod*n+prod.sum(0)
  miss=np.einsum('ij,ik->ijk',a[i]-a[j],b[i]-b[j])
  out[i]-=miss;out[j]-=miss
  return out*(w*P17)
 Hi=incid(x,x);H=Hi.sum(0)/2;l=H.sum(1);h0=l.sum()
 dm=(r0-m)/(22+n);T0=np.sum((m-1)**2);N0=np.trace(noise(t,h,dm))
 beta=max(0.,1-N0/T0) if T0>1e-20 else 0.
 M=1+beta*(m-1)
 d=v=np.zeros(17);dd=np.zeros_like(x)
 c=eta=T=N=ND=q=rho=rhoD=0.
 if h0>1e-20:
  Ai=incid(x,r0/m);A=Ai.sum(0)/2;g=A.sum(1)
  c=float(np.clip(-sum(g)/(h0+374),-.25,.25))
  B=H+22*np.eye(17);inv=np.linalg.inv(B)
  a=mul(inv,l);den=a.dot(l);assert den>0
  def project(y,z):
   sol=mul(inv,y);k=(np.einsum('...i,i->...',sol,l)-z)/den
   sol-=k[...,None]*a
   err=max(abs(mul(B,sol)+k[...,None]*l-y).max(),abs(np.einsum('...i,i->...',sol,l)-z).max())
   assert err<=1e-9*max(1.,abs(g).max())
   return sol,k
  d,eta=project(-g,0.)
  alpha=1/n-(n-1-np.bincount(np.r_[i,j],minlength=n))/E
  Hp=Hi+alpha[:,None,None]*H;lp=Hp.sum(2)
  gp=Ai.sum(2)+alpha[:,None]*g-mul(A,dm/m)
  dd,_=project(-gp-mul(Hp,d)-eta*lp,-np.einsum('ij,j->i',lp,d))
  cov=noise(t,h,dd);N=np.sum(H*cov.T);ND=H.diagonal().dot(cov.diagonal())
  rot=np.roll(d,1);rot-=l.dot(rot)/h0
  T=d.dot(mul(H,d));J=rot.dot(mul(H,rot))
  assert min(T,J,N,ND)>=-1e-12
  T,N,ND=[max(x,0.) for x in [T,N,ND]]
  if min(T,J)>1e-20:
   v=rot*np.sqrt(T/J);q=cap(c,d,v)
   rho=max(0.,1-N/T);rhoD=max(0.,1-ND/T)
   assert abs(l.dot(v))<=1e-9 and abs(v.dot(mul(H,v))-T)<=1e-9*max(1.,T)
 S=dict(h0=h0,c=c,eta=eta,T=T,N=N,ND=ND,q=q,rho=rho,rhoD=rhoD,T0=T0,N0=N0,beta=beta)
 return S,d,v,M,dd,H
