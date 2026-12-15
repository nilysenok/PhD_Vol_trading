from math762 import *
from core759 import factor
import mpmath as mp
import hashlib
mp.mp.dps=76
extra='nd u direction j a b l mass r q ar xr vr px pv pr'.split()
signals=('x','px','v','pv','r','pr')
def profile(book):
 out={}
 dates=list(book)
 cells=[]
 for d,(Y,row,_) in book.items():
  if len(cells)<22:out[d]=[None]*50
  else:
   mean=[]
   for col in zip(*cells[-22:]):
    present=[n for n in col if n is not None]
    mean.append(ratio(sum(present),len(present)) if len(present)>=11 else None)
   out[d]=mean
  cells.append([ratio(r*r*S,Y) if r is not None and Y>0 and d!=BAD else None for r in row])
 return out
def eta(name,d,k):
 b=f'K766|{name}|{d}|{k}'.encode('utf-8')
 return 1-2*(hashlib.sha256(b).digest()[0]%2)
def peer(panel,avg,i,start,end):
 g=median(panel,i,start,end)
 if not g or sum(g)==0:return None
 prior=[]
 for j,rec in enumerate(panel):
  if j==i or rec is None or rec[2]<=0 or None in rec[1][start:end]:continue
  t=avg[j][start:end]
  if None in t:return None
  prior.append(t)
 n=len(prior)
 assert n>=9
 q=[a[(n-1)//2]+a[n//2] for a in map(sorted,zip(*prior))]
 return (g,q) if sum(q)>0 else None
def clock(row):return sum((2*k-49)*r*r for k,r in enumerate(row) if r is not None)
def add(panel,avg,i,date):
 Y,row,_=panel[i]
 if not Y or date==BAD:return [0]*16
 a=F(clock(row),50);b=sum(r*abs(r) for r in row if r is not None)
 l=sum(x*y for x,y in zip(row,row[1:]) if x is not None and y is not None)
 u=direction=j=mass=R=Q=ar=xr=vr=px=pv=pr=nd=T=0
 rev=row.copy()
 for start,end in spans(row):
  r=row[start:end];e,x,v,t=energies(r)
  A=sum(w for w in r if w>0);B=A-sum(r)
  envelope=F(2*A*B*e,(A+B)**2)
  assert abs(v)<=envelope
  u+=F((start+end-50)*e,50)
  direction+=F((A-B)*e,A+B)
  j+=envelope
  sign=eta(NAMES[i],date,start+1)
  px+=sign*x;pv+=sign*v
  rev[start:end]=r[::-1];T+=t
  if len(r)<4:continue
  curves=peer(panel,avg,i,start,end)
  if curves is None:continue
  g,q=curves
  c=sync(r,g);z=sync(r,q)
  assert c==-sync(r[::-1],g) and z==-sync(r[::-1],q)
  mass+=e;nd+=1;R+=c;Q+=z;ar+=abs(c);xr+=x;vr+=v;pr+=sign*c
 assert clock(row)-T==clock(rev)+T
 return [nd]+[round(F(val*S,Y)) for val in [u,direction,j,a,b,l,mass,R,Q,ar,xr,vr,px,pv,pr]]
def measure(cal,dates):
 avgs=[profile(book) for book in cal]
 out=[[] for _ in cal]
 for d in dates:
  panel=[book.get(d) for book in cal];avg=[book.get(d) for book in avgs]
  for i,t in enumerate(panel):
   if t is not None:out[i].append(add(panel,avg,i,d))
 return [(np.array(list(book)),np.array(row,dtype='<i8')) for book,row in zip(cal,out)]
def ask(axes,s):
 out=np.zeros((len(s),len(axes),16),dtype='<i8')
 for i,(ds,z) in enumerate(axes):
  idx=ds.searchsorted(s)-1;ok=idx>=0
  out[ok,i]=z[idx[ok]]
 return out
def sub(g,ix):return mp.matrix([[g[j,k] for k in ix] for j in ix])
def certify(g):
 try:z=mp.inverse(g)
 except (ZeroDivisionError,ValueError):return None
 err=mp.mnorm(g*z-mp.eye(g.rows),mp.inf)
 if err>mp.mpf('1e-42'):return None
 if (1-err)*10**18<=mp.mnorm(z,mp.inf)*sum(g[i,i] for i in range(g.rows)):return None
 return z
def project(g,z,idx):
 last=idx[-1];scale=mp.sqrt(g[last,last])
 if z is None:
  a=sub(g,idx)
  k=len(factor(a)[2])
  e,U,keep=factor(a[:-1,:-1])
  t=U.T*a[:-1,a.cols-1]
  v=a[a.rows-1,a.cols-1]-sum(t[i]**2/e[i] for i in keep) if k>len(keep) else 0
  return k,len(keep),float(scale),float(mp.sqrt(v))
 # Variance of the target after retaining only these predictors
 omitted=[j for j in range(g.rows) if j not in idx]
 inv=z[last,last]
 if omitted:
  d=mp.matrix([z[i,last] for i in omitted])
  inv-=(d.T*mp.lu_solve(sub(z,omitted),d))[0]
 return len(idx),len(idx)-1,float(scale),float(1/mp.sqrt(inv))
def geometry(a,b):
 keys=fields+extra
 for shared in (False,True):
  use=b[:,:,0]>0 if shared else a[:,:,2:5].sum(2)>0
  data=np.column_stack([a[use],b[use]])
  base='n z n2 n3 n4 e2 e3 e4 ax av u direction j a b l t'.split()
  if shared:base+='nd mass ar xr vr q'.split()
  focus=signals[4:] if shared else signals[:4]
  big=base+list(focus)
  if len(data):
   x=np.column_stack([np.full(len(data),S),data[:,[keys.index(t) for t in big]]]).astype(object)
   for j,t in enumerate(big,1):
    if t in ['n','z','n2','n3','n4','nd']:x[:,j]*=S
   gram=mp.matrix((x.T@x).tolist())/(len(x)*S*S)
   inv=certify(gram)
  for tag in focus:
   for strong in [0,1]:
    excluded=[] if strong else dict(x=['t'],v=['direction','j'],r=['q'])[tag[-1]]
    ix=[0]+[j for j,t in enumerate(base,1) if t not in excluded]+[big.index(tag)+1]
    result=project(gram,inv,ix) if len(data) else (0,0,0.,0.)
    yield tag,strong,len(data),result
