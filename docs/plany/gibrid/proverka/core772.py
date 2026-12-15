from core771 import *
from fractions import Fraction
from collections import defaultdict
def ratio(y,f):
 assert np.isfinite(y) and np.isfinite(f) and y>0 and f>0
 return round(U*Fraction(float(y))/Fraction(float(f)))
def record(z,r):
 a,b,c,d=z[1:5];p=z[8:22]
 return [1,r,*p,*[r*v for v in p],b,a,d,c,*[q*v for i,q in enumerate([b,a,d,c]) for v in p[2*i:2*i+2]]]
def squared(z):return z.real*z.real+z.imag*z.imag
def dot(x,y):return x.real*y.real+x.imag*y.imag
def fit(t):
 n,R=t[:2]
 den=max(1,n)*U
 co=mp.mpc
 f=[co(*t[k:k+2])/den for k in range(2,16,2)]
 low=min(sum(i*i for i in t[k:k+2]) for k in range(2,16,2))
 divide=bool(n and 4*low>=den**2)
 m=[co(*(t[k+14+i]*n-R*t[k+i] for i in [0,1]))/(den*max(R,1)) for k in range(2,16,2)]
 g=[n*t[34+i]-t[30+i//2]*t[2+i] for i in range(8)]
 b=[co(g[i],g[i+1])/(8*den**2) for i in range(0,8,2)]
 H=[m[i]*f[i+1]-m[i+1]*f[i] for i in [0,2]]
 A=sum(map(squared,b));B=sum(map(dot,b,m))
 beta=B/A if any(g) else mp.mpf(0)
 def transform(v):
  return f[4]*sum(v[i]/f[i] for i in range(4))/4 if divide else co(0)
 T=transform(m);L=beta*transform(b)
 J=mp.sqrt(sum(map(squared,m[5:]))/2);I=mp.sqrt(sum(map(squared,H))/2)
 fields=dict(n=n,mu=mp.mpf(R)/den,minimum=mp.sqrt(low)/den)
 for key,seq in [('m',m),('h',H)]:
  for i,q in enumerate(seq):
   fields[key+str(i)+'r']=q.real;fields[key+str(i)+'i']=q.imag
 fields.update(tr=T.real,ti=T.imag,gap=abs(T-m[4]),den=A,num=B,beta=beta,sse=sum(squared(u-beta*v) for u,v in zip(m,b)),lr=L.real,li=L.imag,jmag=J,imag=I,cmag=abs(m[4]),divide=int(divide),identified=int(any(g)))
 return fields,dict(T=T,C=m[4],L=L,I=I,J=J),m,f
def estimate(records):
 monthly=defaultdict(lambda:[0]*42)
 for s,z,r in records:
  monthly[s]=[x+y for x,y in zip(monthly[s],record(z,r))]
 totals=list(map(sum,zip([0]*42,*monthly.values())))
 fields,vals,m,f=fit(totals)
 drop={i:mp.mpf(0) for i in vals}
 failed=0
 for rec in monthly.values():
  sub,v,_,_=fit([x-y for x,y in zip(totals,rec)])
  failed+=int(not(sub['divide'] and sub['identified']))
  if not sub['n']:continue
  for k in drop:
   if k in 'TL' and not(sub['divide'] and fields['divide']):continue
   if k=='L' and not(sub['identified'] and fields['identified']):continue
   drop[k]=max(drop[k],abs(v[k]-vals[k]))
 fields.update(months=len(monthly),failed=failed,**{'drop'+k:v for k,v in drop.items()})
 return fields,vals,m,f
def compare(old,new):
 o,X,m,f=old;n,Y,w,g=new
 d=dict.fromkeys('valid dotT dotC dotL dotD cross errT errC errL err0'.split(),0)
 if not (o['divide'] and n['divide'] and o['identified'] and n['identified']):return d
 d['valid']=1
 for k in 'TCL':
  d['dot'+k]=dot(X[k],Y['C']);d['err'+k]=squared(X[k]-Y['C'])
 d['err0']=squared(Y['C'])
 d['dotD']=sum(map(dot,m[5:],w[5:]))/2
 d['cross']=sum(squared(m[i]*g[i+1]-w[i+1]*f[i]) +squared(w[i]*f[i+1]-m[i+1]*g[i]) for i in (0,2))/4
 return d
def make(s,x,y,F,mask,i):
 return [(s[t].astype('datetime64[M]'),x[t,i].tolist(),ratio(y[t,i],F[t,i,1])) for t in np.flatnonzero(mask[:,i]&(x[:,i,0]==1))]
def check(maturity,cut):
 assert all(v<cut for v in maturity)
