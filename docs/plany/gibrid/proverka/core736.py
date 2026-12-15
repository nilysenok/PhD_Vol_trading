from core735 import joint,scaled,NAMES,np,combinations,solve,cross
from core592 import BAD,H
from fractions import Fraction as F
def coeff(p,i,ix):
 a,b=p[i]
 r=[(p[j][0]-a,p[j][1]-b) for j in ix]
 det=[cross(r[(j+1)%3],r[(j+2)%3]) for j in range(3)]
 den=sum(det)
 if den==0:return
 w=[F(0)]*17
 for j,u in zip(ix,det):w[j]=F(u,den)
 assert sum(w)==1 and w[i]==0
 assert sum(u*x for (x,y),u in zip(p,w))==a and sum(u*y for (x,y),u in zip(p,w))==b
 return tuple(w)
def menu(p,i):
 bank={}
 for ix in combinations((k for k in range(17) if k!=i),3):
  w=coeff(p,i,ix)
  if w is not None and min(w)>=0:bank.setdefault(w,ix)
 return list(bank.items())
def distance(u,v):
 return sum(abs(a-b) for a,b in zip(u[0],v[0]))
def name(u):return '+'.join(NAMES[j] for j in u[1])
def far(bank):
 best=None
 for u,v in combinations(bank,2):
  d=distance(u,v)
  if best is None or d>best[-1]:best=(u,v,d)
  if d==2:break
 return best
def address(p,i):
 r=solve(i,p);ix=r[:3];w=coeff(p,i,ix)
 assert tuple(F(t,r[-1]) for t in r[3:6])==tuple(w[j] for j in ix)
 return (w,ix)
def setup(p):
 return [(address(p,i),address(p[-1:]+p[:-1],i),bank,far(bank)) for i in range(17) for bank in [menu(p,i)]]
def signals(ax,days):
 cal=np.unique(np.concatenate([d for d,_ in ax]))
 prev=cal.searchsorted(days)-2
 assert (prev>=0).all()
 x=cal[prev];y=cal[prev+1]
 ok=np.ones(len(days),bool)
 a=[];b=[]
 for d,v in ax:
  i=d.searchsorted(x);j=d.searchsorted(y)
  good=(i>=22)&(j==i+1)&(j<len(d))
  loc=np.flatnonzero(good)
  good[loc]=(d[i[loc]]==x[loc])&(d[j[loc]]==y[loc])
  t=np.zeros((len(days),2),int)
  for k in np.flatnonzero(good):
   q=v[i[k]-22:i[k]+2]
   if not np.isfinite(q).all() or (q<0).any():good[k]=False;continue
   r=list(map(int,np.rint(q*1.e12)))
   c=sum(r[:22])
   if c<=0:good[k]=False;continue
   t[k]=scaled(r[-2],c),scaled(r[-1],c)
  a.append(t[:,0]);b.append(t[:,1]);ok&=good
 return [joint(u,v)['excess'] if k else None for u,v,k in zip(zip(*a),zip(*b),ok)]
def samples(ax,days,price,Z,h):
 out=[]
 r=np.full(price.shape,np.nan)
 v=np.full(price.shape,np.datetime64('NaT','D'))
 for i,(ds,y) in enumerate(ax):
  mask=(ds>=days[0])&(ds<=days[-1]);d=ds[mask];a=y[mask]
  j=days.searchsorted(d[:-h]);g=(a[h:]>=0)&np.isfinite(a[h:])
  r[j[g],i]=np.rint(1.e9*(a[h:][g]/price[j[g],i]))
  v[j[g],i]=d[h:][g]
 for k,z in enumerate(Z):
  if z is None:continue
  out.append((days[k],z,[int(x) if np.isfinite(x) else None for x in r[k]],list(v[k])))
 return out
def fit(data,i=None):
 ids=[j for j in range(17) if j!=i]
 d=[t for t in data if all(t[2][j] is not None for j in ids)]
 n=len(d);z=[a[1] for a in d];s=sum(z)
 last=max((u[3][j] for u in d for j in ids),default=None)
 shifted=sum(len({u[3][j] for j in ids})>1 for u in d)
 den=(n*sum(x*x for x in z)-s*s)*10**9
 assert len(set(t[0] for t in d))==n
 g=None
 if n>=22 and den>0:
  g=[F(0)]*17
  for j in ids:g[j]=F(sum((n*u[1]-s)*u[2][j] for u in d),den)
 return n,last,shifted,g
def dot(port,g):
 return sum((w*t for w,t in zip(port[0],g) if w),F(0))
def envelope(bank,g):
 lo=min(bank,key=lambda t:dot(t,g));hi=max(bank,key=lambda t:dot(t,g))
 width=dot(hi,g)-dot(lo,g)
 if width>0:return lo,hi,distance(lo,hi),width
def gap(pair,g):
 a,b,d=pair[:3];r=dot(b,g)-dot(a,g)
 assert 2*abs(r)<=d*(max(g)-min(g))
 return r,r/d
