from core750 import *
from math import fsum
from bisect import bisect_left,bisect_right
models='FT FJ DT DJ WT WJ'.split()
laws='CADM'
rules='B XP T P OR'.split()+[b+k+l for b in 'RO' for k in models for l in laws]
def even(n,d):
 a,r=divmod(n,d)
 return a+int(2*r>d or (2*r==d and a%2==1))
class Order:
 def __init__(self,q,u):
  self.val=sorted(Fraction(y,a) for y,a in zip(q,u))
  self.prefix=[0]
  for x in self.val:self.prefix.append(self.prefix[-1]+even(x.numerator*10**32,x.denominator))
 def split(self,k,u):
  j=(bisect_left if k%2 else bisect_right)(self.val,Fraction(2*k+1,2*u))
  high=len(self.val)-j
  return high,(self.prefix[-1]-self.prefix[j])*j,self.prefix[j]*high
def mult(a,b,p):
 if not 0<p<1 or b==0:return 0.
 assert a>b>0
 m,n=float(p).as_integer_ratio()
 return float(Fraction((a-b)*n,n*b+m*(a-b)))
def price_coeff(rows,d,m,p,tags):
 act=levels(tags)[1]
 out=np.zeros((len(d),4));err=0
 if not act.any():return out,err
 _,q,stock,med=zip(*rows)
 indices=[Order(q,u) for u in ([1]*len(q),stock,med)]
 for i in np.flatnonzero(act):
  unit=[1,int(d[i]),int(m[i])]
  split=[table.split(unit[1]//11,a) for table,a in zip(indices,unit)]
  assert [n for n,_,_ in split]==tags[i,1:4].tolist()
  if not 0<p[i]<1 or any(b==0 for n,a,b in split):err+=1;continue
  out[i]=[1.]+[mult(a,b,p[i]) for n,a,b in split]
  assert (out[i]>0).all() and (out[i,1:]<=np.nextafter(1/p[i],np.inf)).all()
 return out,err
def parts(r,b):
 a=-b/(1+b)
 x=(r-1)*b;c=r*b*b/(1+b)+(np.log1p(b)-b)
 u=a*(1-r);v=a-np.log1p(a)
 return x,c,u,v
