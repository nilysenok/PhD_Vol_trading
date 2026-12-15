from core736 import samples,F,NAMES,np,H
from core735 import scaled
from functools import lru_cache
from collections import defaultdict
def flags(ax,s):
 ds=np.unique(np.concatenate([d for d,_ in ax]))
 stop=ds.searchsorted(s)
 if stop<2:return
 t,u=ds[stop-2:stop];x=[];y=[]
 for d,r in ax:
  j=int(d.searchsorted(t))
  if j<22 or j+1>=len(d) or d[j]!=t or d[j+1]!=u:return
  q=r[j-22:j+2]
  if not np.isfinite(q).all() or (q<0).any():return
  a=list(map(int,np.rint(q*1.e12)))
  c=sum(a[:22])
  if c==0:return
  x.append(int(scaled(a[-2],c)>0))
  y.append(int(scaled(a[-1],c)>0))
 return x,y
def code(a,b):
 return 17*sum(x*y for x,y in zip(a,b))-sum(a)*sum(b)
def response(r,b):
 c=[17*x-sum(b) for x in b]
 return F(sum(r),17*10**9),F(17*sum(x*y for x,y in zip(c,r)),1000*sum(x*x for x in c))
def cell(r,a,b):
 parts=[[] for _ in range(4)]
 for x,y,t in zip(a,b,r):parts[x*2+y].append(t)
 if all(parts):return sum(F(sum(v)*sign,10**9*len(v)) for sign,v in zip((1,-1,-1,1),parts))
def build(data,b,A):
 out=[]
 for s,z,r,v in data:
  if None in r:continue
  x,y=A[s]
  assert code(x,y)==z and min(v)>s
  w=y[-1:]+y[:-1]
  out.append((set(v),(sum(x),sum(y)),(z,code(x,w)),response(r,b),(cell(r,x,y),cell(r,x,w))))
 return out
def ratio(a,b):
 if b:return F(a,b)
@lru_cache(maxsize=1024)
def scatter(g):
 n=len(g);sx=sum(x for x,y in g);sy=sum(y for x,y in g)
 return n,sx,sy,sum(x*x for x,y in g)-F(sx*sx,n),sum(x*y for x,y in g)-F(sx*sy,n)
def decompose(data,shift,h,check=True):
 group=defaultdict(list)
 for v,k,x,y,j in data:group[k].append((x[shift],y[h]))
 stats=[scatter(tuple(g)) for g in group.values()]
 active=[s[0] for s in stats if s[3]>0]
 wx=sum(s[3] for s in stats);wy=sum(s[4] for s in stats)
 if data:
  n,sx,sy,tx,ty=scatter(tuple((x[shift],y[h]) for v,k,x,y,j in data))
  if check:
   mx=F(sx,n);my=F(sy,n)
   assert tx-wx==sum(k*(F(a,k)-mx)**2 for k,a,b,*_ in stats)
   assert ty-wy==sum(k*(F(a,k)-mx)*(F(b,k)-my) for k,a,b,*_ in stats)
  assert 0<=wx<=tx
 else:tx=ty=0
 return dict(total=ratio(ty,tx),within=ratio(wy,wx),share=ratio(wx,tx),inpart=ratio(wy,tx),outpart=ratio(ty-wy,tx),groups=len(active),rows=sum(active))
def diff(a,b):
 if a is not None and b is not None:return a-b
def effects(data,ch,check):
 if ch=='I':
  full=sum(u[0] is not None for *_,u in data)
  usable=[u for *_,u in data if None not in u]
  n=len(usable);x,y=[ratio(sum(u[k] for u in usable),n) for k in range(2)]
  return dict(full=full,common=n,base=x,control=y,delta=diff(x,y),support=int(n>=22)),[]
 dec=[decompose(data,k,'CB'.index(ch),check) for k in (0,1)]
 x,y=[d['within'] for d in dec]
 return dict(base=x,control=y,delta=diff(x,y),support=int(all(t['groups']>=2 and t['rows']>=22 for t in dec))),dec
def sign(a):return (a>0)-(a<0)
def score(data,ch):
 t,dec=effects(data,ch,True)
 ds=sorted({d for item in data for d in item[0]})
 vals=[]
 for d in ds:
  row,_=effects([u for u in data if d not in u[0]],ch,False)
  if row['delta'] is not None:vals.append((row['delta'],d))
 delta=t['delta']
 changes=None if delta is None else sum(sign(x)!=sign(delta) for x,d in vals)
 t.update(n=len(data),dates=len(ds),undefined=len(ds)-len(vals),changes=changes,passed=0)
 if vals:
  lo,d=min(vals);hi,e=max(vals,key=lambda u:u[0])
  t.update(minimum=lo,firstmin=str(d),maximum=hi,firstmax=str(e))
  t['passed']=int(t['support'] and delta is not None and delta>0 and t['base']>0 and lo>0 and not t['undefined'])
 return t,dec
