from fractions import Fraction as F
from math import lcm
zero=(0,0)
def sub(a,b):return a[0]-b[0],a[1]-b[1]
def add(a,b):return a[0]+b[0],a[1]+b[1]
def mul(a,x):return x*a[0],x*a[1]
def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def det(a,b):return a[0]*b[1]-a[1]*b[0]
def hull(seq):
 a=sorted(set(seq))
 if len(a)==1:return a
 def walk(it):
  r=[]
  for p in it:
   while len(r)>1 and det(sub(r[-1],r[-2]),sub(p,r[-1]))<=0:r.pop()
   r.append(p)
  return r[:-1]
 return walk(a)+walk(reversed(a))
def closest(g):
 edges=list(zip(g,g[1:]+g[:1]))
 p=min(g,key=lambda a:dot(a,a))
 if len(g)>=3 and min(det(a,b) for a,b in edges)>=0:p=zero
 elif len(g)>=2:
  for a,b in edges:
   u=sub(b,a);n=-dot(a,u);d=dot(u,u)
   if 0<n<d and det(a,b)**2<d*dot(p,p):p=add(a,mul(u,F(n,d)))
 r=F(dot(p,p))
 assert min(dot(p,a) for a in g)==r
 return p,r
def entry(g,n):
 p,r=closest(g)
 return dict(n=n,vertices=len(g),num=r.numerator,den=r.denominator,possible=int(r>0),strict=int(2*r>n*n)),p,r
def even(a,b):
 q,r=divmod(a,b)
 return q+int(2*r>b or (2*r==b and q%2))
def grad(rows):
 den=[10**9+r for r,c,y,xp in rows]
 w=lcm(*den)
 a=[(2*r*(w//k),c*(w//k)) for (r,c,y,xp),k in zip(rows,den)]
 n=len(rows);cx=sum(x for x,y in a);cy=sum(y for x,y in a)
 for (x,y),(_,_,v,xp) in zip(a,rows):
  u,j=v.as_integer_ratio();q,k=xp.as_integer_ratio()
  num=(q*j-u*k)*10**9;div=2*n*w*q*j
  yield even((x*n-cx)*num,div),even((y*n-cy)*num,div)
def scatter(rows,dates):
 if len(rows)<22:return {None:zero},0
 bank={};whole=zero
 for p,dd in zip(grad(rows),dates):
  whole=add(whole,p)
  assert len(dd)==len(set(dd))==24
  for d in dd:bank[d]=add(bank.get(d,zero),p)
 return {None:whole,**{d:sub(whole,z) for d,z in bank.items()}},len(rows)
def panel(allm):
 m=len(allm);ns=[];per=[];base=[];sync={};total=zero;ind=[zero]
 for q,n in allm:
  ns.append(n);g=hull(q.values());base.append(g)
  per.append(entry(g,n)[0])
  total=add(total,q[None])
  for day,x in q.items():sync[day]=add(sync.get(day,zero),sub(x,q[None]))
  ind=hull(add(a,b) for a in ind for b in g)
 together=[add(total,v) for v in sync.values()]
 pooled=hull(mul(a,m) for g in base for a in g)
 prev=None;out={}
 for k,t,n in [('S',hull(together),sum(ns)),('I',ind,sum(ns)),('P',pooled,m*max(ns))]:
  rec,p,r=entry(t,n)
  assert prev is None or prev>=r
  prev=r
  v=[min(dot(a,p) for a in g) for g in base]
  left=min(dot(a,p) for a in together);right=sum(v)
  assert left>=right>=m*min(v) and dict(S=left,I=right,P=m*min(v))[k]==r
  gap=F(left-right)
  out[k]=dict(**rec,pos=sum(x>0 for x in v),neg=sum(x<0 for x in v),gap_num=gap.numerator,gap_den=gap.denominator,ready=sum(n>=22 for n in ns),personal=sum(v['possible'] for v in per),certified=sum(v['strict'] for v in per))
 return per,out
