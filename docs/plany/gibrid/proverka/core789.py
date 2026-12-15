from math762 import np,F,prices,BAD,NAMES,filters
unit=10**9
half=F(1,2)
def daily(q,row,L):
 if not L:return [0]*4
 z=[x*y for x,y in zip(row,row[1:]) if x is not None and y is not None]
 X=sum(z);assert abs(X)<=q
 r=round(F(unit*22*q,L));c=round(F(unit*44*X,L))
 assert abs(c)<=2*r+1
 return [1,len(z),r,c]
def matrix(ds,t,p,y,name):
 series=prices(ds,t,p);assert all((q>0)==(v>0) for (q,_),v in zip(series,y))
 days=[]
 for k,(d,(q,row)) in enumerate(zip(ds,series)):
  ok=k>=22 and d!=BAD and (name!='IRAO' or BAD not in ds[k-22:k])
  L=sum(item[0] for item in series[k-22:k]) if ok else 0
  days.append(daily(q,row,L))
 return np.array(days,dtype='<i8')
def sums(rows):
 s=t=u=v=w=0
 for m,x,y in rows:s+=x;t+=y;u+=x*x;v+=x*y;w+=y*y
 return len(rows),s,t,u,v,w
def moments(n,s,t,u,v,w):
 return n*u-s*s,n*v-s*t,n*w-t*t
def within(rows):
 groups={}
 for r in rows:groups.setdefault(r[0],[]).append(r)
 parts=[(len(v),*moments(*sums(v))) for v in groups.values()]
 return tuple(sum((F(g[j],g[0]) for g in parts),F(0)) for j in (1,2,3))
def clip(N,T):
 return max(-half,min(half,F(-N,T))) if T else F(0)
def score(v,b):
 E,N,T=v
 return E+b*(2*N+b*T)
def fit(rows):
 n,s,t,u,v,w=sums(rows)
 base=moments(n,s,t,u,v,w);cond=within(rows)
 if n<22:return dict(Z=F(0),H=half,V=F(0),D=F(0),M=F(0)),(F(0),F(0),0,0),base,cond
 allm=[base]
 for _,x,y in rows:allm.append(moments(n-1,s-x,t-y,u-x*x,v-x*y,w-y*y))
 bs=[clip(N,T) for _,N,T in allm]
 lo=min(bs);hi=max(bs)
 d=max(lo,0)+min(hi,0);b=clip(*cond[1:])
 assert score(cond,b)<=cond[0]
 for _,N,T in allm:
  assert d*(2*N+d*T)<=0
 return dict(Z=F(0),H=half,V=bs[0],D=F(d),M=b),(lo,hi,sum(x>0 for x in bs),sum(x<0 for x in bs)),base,cond
def variance(z,n,b):return F(score(z,b),(n*unit)**2) if n else F(0)
