from core759 import rawdata,panel,P10,F,np,H,NAMES,label
from core756 import scaled
from functools import lru_cache
import math
rules='ZIRCD'
@lru_cache(None)
def kernel(h):
 ds=[i*(i+1) for i in range(1,h+1)]
 l=math.lcm(*ds)
 return l,[l//u for u in ds]
def ratio(a,b):
 assert b>0
 k,u=divmod(a,b)
 return k+int(2*u>b or (2*u==b and k%2))
def impulse(f,q):return ratio((22*q-f)*P10,22*q+f) if f>0 else 0
def past(a):
 return np.array([[impulse(f,q) for f,q in row] for row in a.reshape(-1,44,2).tolist()],dtype='<i8').reshape(a.shape[:3])
def paths(axes,s,h):
 seq=[]
 for d,_ in axes:
  ix=d.searchsorted(s)
  seq.append([tuple(d[t-h:t].astype(int).tolist()) if t>=h else None for t in ix])
 return list(zip(*seq))
def sums(row,h):
 m=sum(row[-22:])
 return m,[c*(22*z-m) for c,z in zip(kernel(h)[1],row)]
def groups(i,full,dates):
 keep=[j for j in range(len(dates)) if j!=i]
 return [[j for j in keep[r::2] if full[j] and dates[i] is not None and dates[j]==dates[i]] for r in range(2)]
def donor(p,full,dates):
 a=[]
 for i in range(len(full)):
  x,y=groups(i,full,dates)
  n=min(len(x),len(y))
  u=sum(p[j] for j in x)*sum(p[j] for j in y)
  a.append((n,(u,len(x)*len(y)) if full[i] and n>=4 else None))
 return a
def assess(u,full,calendar,h):
 mask=np.zeros(full.shape,bool);negative=0;least=8;info=[]
 for j,(rows,d,q) in enumerate(zip(u.tolist(),calendar,full)):
  p=[sum(sums(row,h)[1]) for row in rows]
  cur=[]
  for i,(k,data) in enumerate(donor(p,q,d)):
   least=min(least,k);mask[j,i]=data is not None
   if data is not None and data[0]<0:negative+=1
   cur.append(data)
  info.append(cur)
 return mask,least,negative,info
def forecast(row,h,k,data):
 l,c=kernel(h);total=22*l
 m,e=sums(row,h)
 var=(22*sum(z*z for z in row[-22:])-m*m)*sum(z*z for z in c)
 mu=sum(c)*m
 g,n=(var,1) if data is None else data
 score=[(0,1),(var,1),(22*var+sum(v*v for v in e),23),(22*n*var+max(0,g),23*n),(22*var+sum(e)**2,23)]
 return [[ratio(x+t*y,P10*total*total*y) for x,y in score] for t in [0,(k*total-mu)**2]]
def future(seq,t,h):
 assert t+h<=len(seq)
 y=[]
 for j in reversed(range(t,t+h)):
  q=seq[j-22:j+1]
  f=sum(q[:-1]) if len(q)==23 and None not in q else 0
  y.append(impulse(f,q[-1]) if f>0 else None)
 return y
def fact(row,h,k,path):
 l,c=kernel(h);total=22*l
 m=sum(row[-22:])
 mu=sum(c)*m
 U=22*sum(w*(z or 0) for z,w in zip(path,c))
 return [ratio(t*t,P10*total*total) for t in (U-mu,k*total-U)]
def mature(v,cut):assert not v or max(v)<cut
