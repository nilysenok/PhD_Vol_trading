from core746 import label,H,NAMES,np
from core756 import scaled
from decimal import Decimal as DQ,getcontext
from math import fsum
from fractions import Fraction
getcontext().prec=68
channels='ZCR'
rules='B XP T P OR L Z0 Z5 C0 C5 R0 R5'.split()
def windows(axes,s,h):
 out=np.full((len(s),len(axes),2,3),-1,dtype='<i8')
 for i,(ds,y) in enumerate(axes):
  idx=ds.searchsorted(s);seq=scaled(y[:idx[-1]])
  for j,t in enumerate(idx):
   z=[]
   for d in (0,5):
    e=t-d;q=e+h-23
    if q<22:break
    a=seq[q-22:q]+seq[e-22:e]
    if None in a:break
    u=sum(a[:22]);v=sum(a[22:])
    if min(u,v)<=0:break
    z.append([u,seq[q],v])
   if len(z)==2:out[j,i]=z
 return out
def one(vals,xp):
 if vals[0][0]<0:return (0.,)*8
 f,y,a=vals[0]
 m,n=xp.as_integer_ratio()
 b=22*10**12*m
 z=[];c=[]
 for F,Y,A in vals:
  z.append(float(1-(DQ(22*F)/(21*F+22*Y)).sqrt()))
  c.append(max(-1.,float(1-(DQ(22*(A-Y)+F)/(22*A)).sqrt())))
 return ((a*n-b)/(a*n+b),(22*y-f)/(22*y+f),*z,*c,*[max(t,0.) for t in z])
def features(w,xp):
 data=[one(v,float(f)) for v,f in zip(w.reshape(-1,2,3).tolist(),xp.flat)]
 a=np.array(data).reshape((*xp.shape,8))
 assert np.abs(a).max()<=1
 return a
B=1<<67;M=1<<248
def asint(x):
 m,n=float(x).as_integer_ratio();assert M%n==0
 return m*(M//n)
def root(x,a,r,counts):
 if not x:return 0
 z=[(v,b+M*B,n,t) for v,b,n,t in zip(x,a,counts,r) if v]
 if not z:return 0
 constant=sum((v*t)//(M*n) for v,_,n,t in z)
 cells=[(v*M*B//n,b,v) for v,b,n,_ in z]
 def sign(p):
  g=constant+p*22*(M//B)-sum(c//(b+v*p) for c,b,v in cells)
  if abs(g)<1<<30:
   u=sum(Fraction(v,n)*(Fraction(t,M)-Fraction(M*B,b+v*p)) for v,b,n,t in z)+Fraction(p*22,B)
   return (u>0)-(u<0)
  return (g>0)-(g<0)
 lo=-B//8;hi=B//8
 if sign(lo)>=0:return lo
 if sign(hi)<=0:return hi
 for j in range(64):
  mid=(lo+hi)//2
  t=sign(mid)
  if not t:return mid
  if t>0:hi=mid
  else:lo=mid
 assert hi-lo==2
 return lo+1
def pack(s,v,ok,y,xp,x):
 j,i=np.where(ok)
 n=np.bincount(j)[j].tolist()
 z=[[asint(u) for u in row] for row in x[ok].tolist()]
 r=[]
 for u,b in zip(y[ok],xp[ok]):
  a,c=float(u).as_integer_ratio();p,q=float(b).as_integer_ratio()
  r.append((a*q*M)//(c*p))
 return s[j],i,v[ok],z,r,n
def fit(mem,cut):
 if not mem:return [0]*8
 t,i,v,z,r,n=zip(*mem)
 assert all((u<cut).all() for u in v)
 x=sum(z,[]);r=sum(r,[]);n=sum(n,[])
 mask=np.any(np.array(x,dtype=object)!=0,axis=1)
 if len(np.unique(np.concatenate(t)))<22 or len(np.unique(np.concatenate(i)))!=17:return [0]*8
 vals=list(zip(*x))
 a=[0]*len(x);theta=[]
 for j,row in enumerate(vals):
  b=root(row,a,r,n);theta.append(b)
  if j<2:a=[c+b*k for c,k in zip(a,row)]
 return theta
def issue(theta,x):
 u,v,*rest=theta;b=[];z=[]
 for row in x.reshape(-1,8).tolist():
  p,q,*t=map(asint,row)
  a=u*p+v*q
  inc=[i*j for i,j in zip(rest,t)]
  z.append([d/(B*M) for d in inc])
  b.append([a/(B*M),*[(a+d)/(B*M) for d in inc]])
 return np.array(b).reshape((*x.shape[:-1],7)),np.array(z).reshape((*x.shape[:-1],6))
