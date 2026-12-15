from core751 import *
archive_rules=rules
laws='CBADGVM'
rules=archive_rules[:5]+[b+k for b in 'RO' for k in ['D0','M0']+[m+l for m in models for l in laws]]
def coeff(n,k,s,t,p):
 if not(0<p<1 and 0<k<n and 0<t<s):return None
 a,b=float(p).as_integer_ratio()
 num=n*t-k*s
 den=k*(s-t)*b+a*num
 assert den>0 and -den<=num*(b-a) and num*a<=den
 return float(Fraction(num*b,den))
def group(x,hi):
 return sum(hi),sum(x),sum(y for y,g in zip(x,hi) if g)
class Sorted:
 def __init__(self,q,u,*x):
  order=sorted((Fraction(y,a),i) for i,(y,a) in enumerate(zip(q,u)))
  self.keys=[f for f,i in order]
  self.prefix=[]
  for seq in x:
   row=[0]
   for f,i in order:row.append(row[-1]+seq[i])
   self.prefix.append(row)
 def split(self,k,u):
  j=(bisect_left if k%2 else bisect_right)(self.keys,Fraction(2*k+1,2*u))
  return [(len(self.keys)-j,r[-1],r[-1]-r[j]) for r in self.prefix]
def cross(rows,d,m,tags,p,delta):
 on=levels(tags)[1]
 out=np.ones((len(d),44));neg=np.zeros(6,int);bad=0
 if not on.any():return out,neg,bad
 n=len(rows)
 _,q,stock,med=zip(*rows)
 X=[y*10**32 for y in q]
 Z=[[even(x,u) for x,u in zip(X,f)] for f in [stock,med]]
 hist=[11*y>u for y,u in zip(q,stock)]
 B,D,V=[group(z,hist) for z in [X,*Z]]
 A=Sorted(q,[1]*n,X);M=Sorted(q,med,X,Z[1])
 for j in np.flatnonzero(on):
  a,c=int(d[j]),int(m[j])
  l=a//11
  a0,=A.split(l,1);g0,m0=M.split(l,c)
  assert tags[j,9]==0 and [a0[0],D[0],m0[0],B[0]]==tags[j,1:5].tolist()
  k=[coeff(n,*z,p[j]) for z in [B,a0,D,g0,V,m0]]
  if None in k:bad+=1;continue
  u=np.array([float(Fraction(a*D[1],B[1])),float(Fraction(c*V[1],B[1]))])
  vals=1+delta[j,:,None]*np.array([1.,*k])
  if min(u.min(),vals.min())<=0:bad+=1;continue
  neg+=np.array(k)<0
  out[j,:2]=u;out[j,2:]=vals.ravel()
 assert np.isfinite(out).all()
 return out,neg,bad
