from itertools import combinations
from collections import defaultdict, Counter
import numpy as np
from core592 import NAMES
SPECS=('main','split0','split1','rolling','disjoint')
def rnd(a,b):
 assert isinstance(a,int) and isinstance(b,int) and b>0
 k,u=divmod(abs(a),b)
 return (k+int(2*u>=b))*(1 if a>=0 else -1)
def scaled(a,c):
 return rnd((22*a-c)*10**6,22*a+c)
def panel(raw):
 assert list(raw.columns)==['ticker','date','rv']
 assert set(raw.ticker)==set(NAMES) and list(NAMES)==sorted(NAMES)
 assert not raw.duplicated(['date','ticker']).any()
 assert np.isfinite(raw.rv).all() and (raw.rv>=0).all() and raw.date.dt.year.eq(2014).all()
 tab=raw.pivot(index='date',columns='ticker',values='rv').loc[:,list(NAMES)].sort_index()
 pairs={};names=[]
 for col in NAMES:
  t=tab[col].dropna()
  y=list(map(int,np.rint(t.to_numpy()*1.e12)))
  names.append({t.index[k]: (y[k],y[k+1],sum(y[k-22:k]),sum(y[k-44:k-22]),y[k-22]) for k in range(44,len(y)-1)})
 for d,e in zip(tab.index,tab.index[1:]):
  if d not in names[0] or tab.loc[e].isna().any():continue
  rows=[]
  for name in names:
   if d not in name:break
   a,b,C,D,left=name[d]
   j=C-left+a
   if min(C,D,j)<=0:break
   rows.append((scaled(a,C),scaled(b,C),scaled(b,j),scaled(b,D)))
  if len(rows)==len(NAMES):pairs[(str(d.date()),str(e.date()))]=tuple(zip(*rows))
 return pairs
def joint(a,f):
 x={i for i,v in enumerate(a) if v>0}
 y={i for i,v in enumerate(f) if v>0}
 k,m=len(x),len(y)
 z=len(x&y);shift=len(x&{(i+1)%17 for i in y})
 lo=max(0,k+m-17);hi=min(k,m)
 assert lo<=z<=hi and lo<=shift<=hi
 return dict(k=k,m=m,z=z,shift=shift,lo=lo,hi=hi,excess=17*z-k*m)
def slope(x,y,m=1):
 sx=sum(x);n=len(x)
 den=n*sum(a*a for a in x)-sx*sx
 if not den:return None
 return rnd(10**6*m*(n*sum(a*b for a,b in zip(x,y))-sx*sum(y)),den)
def profile(rows,spec):
 a=[v[0] for v in rows];f=[v[{'rolling':2,'disjoint':3}.get(spec,1)] for v in rows]
 points=[]
 for i in range(17):
  others=[j for j in range(17) if i!=j]
  if spec.startswith('split'):others=others[int(spec[-1])::2]
  b=slope([sum(x[j] for j in others) for x in a],[x[i] for x in a],len(others))
  l=slope(*[[17*x[i]-sum(x) for x in group] for group in (a,f)])
  if None in (b,l):return None
  points.append((b,l))
 return points
def cross(a,b):return a[0]*b[1]-b[0]*a[1]
def separated(offset):
 if (0,0) in offset:return False
 for a in offset:
  ks=[cross(a,b) for b in offset]
  if min(ks)<0<max(ks):continue
  if all(k or a[0]*b[0]+a[1]*b[1]>0 for k,b in zip(ks,offset)):return True
 return False
def solve(i,p):
 a,b=p[i]
 other=[j for j in range(len(p)) if j!=i]
 xy=[(u-a,v-b) for u,v in p]
 det=[[cross(s,t) for t in xy] for s in xy]
 best=None
 for j,k,h in combinations(other,3):
  u=det[k][h];v=det[h][j];w=det[j][k]
  s=u+v+w
  if not s:continue
  if s<0:u,v,w,s=-u,-v,-w,-s
  tot=abs(u)+abs(v)+abs(w)
  if best is None or tot*best[-1]<best[-2]*s:
   best=(j,k,h,u,v,w,tot,s)
   if tot==s:break
 if best is None:return None
 j,k,h,u,v,w,tot,s=best
 assert u+v+w==s and s>0
 for t in range(2):assert u*p[j][t]+v*p[k][t]+w*p[h][t]==p[i][t]*s
 assert (tot>s)==separated([xy[j] for j in other])
 return best
def report(pairs):
 m=len(pairs)//2
 day=sorted(set(t for pair in pairs for t in pair))
 full=list(pairs.values())
 for spec in SPECS:
  yield spec,'all',full
 yield 'main','first',full[:m]
 yield 'main','last',full[m+1:]
 for date in day:
  yield 'main',date,[v for pair,v in pairs.items() if date not in pair]
