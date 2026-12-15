from math762 import np,H,label,BAD,NAMES,prices,F
import mpmath as mp
import math
mp.mp.dps=55
U=10**9
signals=dict(f=24,p=25,s=26)
def sphere(n,e):
 a=1;total=1
 for m in range(1,36):
  a=a*(-n*e)/(2*m*(n+2*m-2))
  total+=a
 return total
def split(row):
 cols=[[] for _ in range(4)]
 for j,v in enumerate(row):
  if v is not None:cols[4*j//50].append(v)
 return cols
def analytic(cols,q,high=False):
 z=mp if high else math
 unit=z.sqrt(q);A=B=D=W=vtotal=1;pair=cross=sq=other=sumu=sumw=0
 for r in cols:
  n=len(r)
  if not n:continue
  t=o=v=0
  vv=1
  for k in r:
   x=k/unit
   a=z.cos(x);u=z.sin(x)/a
   A*=a;vv*=2*a*a-1
   pair+=u*t;sq+=u*u*o
   t+=u;o+=u*u
  cross+=t*sumu;other+=o*sumw
  sumu+=t;sumw+=o
  W*=(1+vv)/2;vtotal*=vv
  B*=z.cos(sum(r)/unit)
  D*=sphere(n,sum(k*k for k in r)/(unit*unit))
 C=z.cos(sum(map(sum,cols))/unit)
 P2=-A*pair;S2=-A*cross
 RP=W-A*A*(1+sq);RS=(1+vtotal)/2-W-A*A*other
 f=A-D;p=B-A-P2;s=C-B-S2
 assert A<z.exp(-.5) and min(RP,RS)>=-1e-11
 assert abs(f+p+s+P2+S2-C+D)<1e-11
 return [A,B,C,D,P2,S2,max(0,RP),max(0,RS),f,p,s]
def one(row,Q):
 cols=split(row);powers=[sum(k*k for k in r) for r in cols]
 q=sum(powers);assert 0<=q<=Q
 live=int(sum(v>0 for v in powers)>=2)
 out=[live,sum(map(len,cols)),round(F(q*U,Q or 1))]
 for r,u in zip(cols,powers):out.extend([len(r),r.count(0),round(F(u*U,q or 1))])
 if not live:return out+[0]*12
 vals=analytic(cols,q)
 if any(abs(abs(x*U-round(x*U))-.5)<.003 for x in vals):
  y=[int(mp.nint(x*U)) for x in analytic(cols,q,True)]
 else:y=[round(x*U) for x in vals]
 L=round(F(U*sum(k**4 for r in cols for k in r),q*q))
 return out+y[:4]+[L]+y[4:]
def compute(ds,series,name,subset):
 return np.array([one(series[k][1],series[k][0]) if ds[k]!=BAD else [0]*27 for k in subset],'<i8')
def history(ds,t,p,rv,name):
 z=prices(ds,t,p)
 assert all((u>0)==(v>0) for (u,_),v in zip(z,rv))
 return ds,compute(ds,z,name,range(len(ds)))
def query(hs,s):
 a=np.zeros((len(s),len(hs),27),dtype='<i8')
 for i,(ds,z) in enumerate(hs):
  j=ds.searchsorted(s)-1;ok=j>=0
  a[ok,i]=z[j[ok]]
 return a
