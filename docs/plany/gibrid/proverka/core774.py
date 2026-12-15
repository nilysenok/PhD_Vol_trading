from math762 import *
from decimal import Decimal as T, getcontext
getcontext().prec=87
unit=10**12
scale=720720
signals=dict(a=52,b=53,c=54)
patterns=((1,1,1,1),(1,1,-1,-1),(1,-1,1,-1),(1,-1,-1,1))
def share(x):return round(unit*x)
def val(x):return T(x.numerator)/T(x.denominator)
def distribute(parts,q):
 assert all(x>=0 for x in parts) and abs(sum(parts)-q)<=T('1e-50')*q
 z=[round(t*unit/q,45) for t in parts]
 out=list(map(int,z));rem=unit-sum(out)
 assert 0<=rem<len(z)
 for i in sorted(range(len(z)),key=lambda i:out[i]-z[i])[:rem]:out[i]+=1
 assert sum(out)==unit
 return out
def one(cal,d):
 rows=[x.get(d,(0,[None]*50))[1] for x in cal]
 slots=[[(i,r) for i,r in enumerate(z) if r is not None] for z in zip(*rows)]
 geo=[[[] for _ in range(4)] for _ in rows]
 for j,v in enumerate(slots):
  n=len(v)-1
  if n<9:continue
  total=sum(x for _,x in v);mask=sum(1<<i for i,_ in v)
  for i,r in v:geo[i][4*j//50].append((j,r,(total-r)*(scale//n),n,mask^(1<<i)))
 out=[]
 for i,rec in enumerate(cal):
  if d not in rec:out.append(None);continue
  q=rec[d][0]
  if not q or d==BAD:
   z=[0]*55;z[43]=unit if q else 0;out.append(z);continue
  vec=[];a=[];u=q;totP=totV=0;good=1;s=F();diag=F()
  for g in geo[i]:
   R=sum(r*r for j,r,m,n,k in g);V=sum(m*m for j,r,m,n,k in g)
   P=sum(r*m for j,r,m,n,k in g);D=F(sum((r*m)**2 for j,r,m,n,k in g),V or 1)
   t=F(P*P,V or 1)
   assert 0<=t<=R and 0<=D<=R
   good*=int(V>0);totP+=P;totV+=V;u-=R;s+=t;diag+=D
   a.append(T(P)/T(V).sqrt() if V else T(0))
   change=sum(b[0]==z[0]+1 and b[-1]!=z[-1] for z,b in zip(g,g[1:]))
   vec.extend((len(g),sum(z[1]==0 for z in g),sum(z[2]!=0 for z in g),sum(z[3] for z in g),change,(P>0)-(P<0),share(F(R,q)),share(t/q),share(D/q),share(F(V,V+scale**2*q))))
  W=[sum(sign*t for sign,t in zip(pattern,a))**2/4 for pattern in patterns]
  assert abs(sum(W)-val(s))<=T('1e-50')*q and u>=0
  z=distribute([T(u),val(q-u-s),*([*W,T(0)] if good else [T(0)]*4+[val(s)])],q)
  o=F(totP**2,totV or 1)
  assert o<=s
  Z=sum(z[2:6]);base=share(diag/q)
  result=[good,sum(map(len,geo[i])),sum(r is not None for r in rows[i]),*vec,*z,share(o/q),base,4*z[2]-Z,2*z[3]-z[4]-z[5],good*(Z-base)]
  assert len(result)==55 and max(map(abs,result))<2**63
  out.append(result)
 return out
def collect(ds,t,p,rv,name):
 z=prices(ds,t,p)
 assert all((q>0)==(v>0) for (q,_),v in zip(z,rv))
 return dict(zip(ds,z))
def history(cal,dates):
 records=[one(cal,d) for d in dates]
 return [(np.array(list(a)),np.array([r[i] for r in records if r[i] is not None],dtype='<i8')) for i,a in enumerate(cal)]
def query(hs,s):
 a=np.zeros((len(s),len(hs),55),dtype='<i8')
 for i,(ds,z) in enumerate(hs):
  j=ds.searchsorted(s)-1;ok=j>=0
  a[ok,i]=z[j[ok]]
 return a
