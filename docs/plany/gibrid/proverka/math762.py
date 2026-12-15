from core746 import label,H,NAMES,np
from core592 import BAD
from fractions import Fraction as F
from core756 import scaled
from core761 import ratio
S=10**12
fields='n z n2 n3 n4 few flat nc e2 e3 e4 ec x v c t ax av ac xc vc'.split()
signals='xvc'
def filters(y):
 import pandas as pd
 if y not in [2016,2018]:raise ValueError('unsupported prefix')
 return [('timestamp','>=',pd.Timestamp(2014,1,1)),('timestamp','<',pd.Timestamp(y+1,1,1))]
def prices(ds,t,p):
 assert (np.diff(t)>np.timedelta64(0,'s')).all() and (p>0).all() and np.isfinite(p).all()
 u=np.log(p[1:]/p[:-1])
 r=np.rint(u*10**10).astype(np.int64)
 assert np.array_equal(r==0,p[1:]==p[:-1])
 days=t[1:].astype('datetime64[D]')
 d,j=np.unique(days,return_index=True)
 np.testing.assert_equal(ds,d)
 out=[]
 for a,b in zip(j,[*j[1:],len(r)]):
  Y=sum(x*x for x in r[a:b].tolist())
  out.append([Y,[None]*50])
 dt=np.timedelta64(10,'m')
 j=ds.searchsorted(days)
 off=(t[1:]-days)/np.timedelta64(1,'m')-600
 ok=(t[1:]-t[:-1]==dt)&(off>=10)&(off<=500)&(off%10==0)
 for k,i,v in zip(j[ok].tolist(),(off[ok]//10-1).astype(int).tolist(),r[ok].tolist()):
  out[k][1][i]=v
 return out
def normal(ds,y,name):
 q=scaled(y)
 for j,d in enumerate(ds):
  if j<22 or (name=='IRAO' and ds[j-22]<=BAD<d and BAD in ds[j-22:j]):yield 0
  else:yield sum(q[j-22:j])
def collect(ds,t,p,rv,name):
 return {d:(Y,row,f) for d,(Y,row),f in zip(ds,prices(ds,t,p),normal(ds,rv,name))}
def spans(row):
 zero=None
 for i,v in enumerate(row):
  if v is None:zero=None
  elif v==0:
   if zero is not None and i-zero>=3:yield zero+1,i
   zero=i
def invariants(r):
 return (sum(r),sum(t*t for t in r if t<0),sum(t*t for t in r if t>0),sum(abs(t*s) for t,s in zip(r,r[1:])))
def energies(r):
 m=len(r)
 a=[x*x for x in r];e=sum(a)
 u=v=area=0
 for x in r:
  area+=u*abs(x)-v*x
  u+=x;v+=abs(x)
 time=sum((2*j-m+1)*z for j,z in enumerate(a))
 return e,F(time,m-1),F(e*area,v*v),time
def median(panel,i,start,end):
 others=[]
 for j,rec in enumerate(panel):
  if j==i or rec is None:continue
  _,r,f=rec
  if f<=0 or None in r[start:end]:continue
  others.append([ratio(220000*z*z,f) for z in r[start:end]])
 n=len(others)
 if n<9:return None
 g=[]
 for col in zip(*others):
  a=sorted(col);g.append(a[(n-1)//2]+a[n//2])
 return g
def sync(r,g):
 m=len(g);L=list(range(1-m,m,2))
 yy=sum(x*x for x in L);xy=sum(x*y for x,y in zip(L,g))
 a=[x*x for x in r]
 return F(sum((x-y)*(yy*v-xy*l) for x,y,v,l in zip(a,a[::-1],g,L)),yy*sum(g))
def daily(panel,i):
 Y,row,_=panel[i]
 n=sum(x is not None for x in row);z=row.count(0)
 cnt=[n,z]+[0]*6
 amounts=[0]*4
 X=V=C=T=AX=AV=AC=XC=VC=0
 for start,end in spans(row):
  r=row[start:end];m=len(r);kind=min(m-2,2)
  assert row[start-1]==row[end]==0 and all(r)
  assert invariants(r)==invariants(r[::-1])
  e,x,v,t=energies(r)
  assert energies(r[::-1])==(e,-x,-v,-t)
  cnt[kind+2]+=1;amounts[kind]+=e
  X+=x;V+=v;T+=t;AX+=abs(x);AV+=abs(v)
  if m<4:continue
  g=median(panel,i,start,end)
  if g is None:cnt[5]+=1;continue
  if not sum(g):cnt[6]+=1;continue
  c=sync(r,g);assert sync(r[::-1],g)==-c
  C+=c;AC+=abs(c);XC+=x;VC+=v
  cnt[7]+=1;amounts[3]+=e
 assert cnt[4]==sum(cnt[5:]) and sum(amounts[:3])<=Y
 return cnt+[round(F(z*S,Y)) if Y else 0 for z in [*amounts,X,V,C,T,AX,AV,AC,XC,VC]]
def one(cal,d):
 panel=[book.get(d) for book in cal]
 return [None if info is None else [0]*21 if d==BAD else daily(panel,i) for i,info in enumerate(panel)]
def history(cal,dates):
 raw=[one(cal,d) for d in dates]
 return [(np.array(list(book)),np.array([row[i] for row in raw if row[i] is not None],dtype='<i8')) for i,book in enumerate(cal)]
def query(hs,s):
 out=np.zeros((len(s),len(hs),21),dtype='<i8')
 for i,(ds,z) in enumerate(hs):
  j=ds.searchsorted(s)-1;ok=j>=0
  out[ok,i]=z[j[ok]]
 return out
