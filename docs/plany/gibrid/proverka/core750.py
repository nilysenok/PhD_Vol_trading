from core742 import morning,paths,axis,pd,NAMES,np,H
from fractions import Fraction
from itertools import combinations
pairs=list(combinations(range(4),2));flags='ADMH'
def market(m):
 a=[]
 for row in m:
  ok=(row[:,0]>0)&(row[:,1]>0)
  t=sorted(map(int,row[ok,1]));n=len(t)
  a.append((n,sum(1<<int(i) for i in np.flatnonzero(ok)),0 if n<9 else t[n//2]+t[(n-1)//2]))
 return np.asarray(a,dtype='<i8')
def count(x):return bin(x).count('1')
class Table:
 def __init__(self,q,u):
  data=sorted((Fraction(y,a),j) for j,(y,a) in enumerate(zip(q,u)))
  self.p=[(f.numerator,f.denominator) for f,j in data]
  self.bits=[(1<<len(q))-1]
  for f,j in data:self.bits.append(self.bits[-1]^(1<<j))
 def high(self,k,u):
  cut=2*k+1
  lo=0;hi=len(self.p)
  while lo<hi:
   mid=(lo+hi)//2
   a,b=self.p[mid]
   r=a*2*u-b*cut
   if r>0 or (r==0 and k%2):hi=mid
   else:lo=mid+1
  return self.bits[lo]
def tally(history,d,m,cut):
 assert all(t<cut for t,*_ in history)
 assert len(set(t for t,*_ in history))==len(history)
 n=len(history)
 out=np.zeros((len(d),11),'<i8')
 if n==0:return out
 v,q,old,med=zip(*history)
 A=Table(q,[1]*n);D=Table(q,old);M=Table(q,med)
 H0=sum(1<<j for j,(y,t) in enumerate(zip(q,old)) if 11*y>t)
 for j,(da,ma) in enumerate(zip(map(int,d),map(int,m))):
  if min(da,ma)<=0:continue
  k=da//11;sets=A.high(k,1),D.high(k,da),M.high(k,ma),H0
  out[j]=[n,*map(count,sets),*(count(sets[a]^sets[b]) for a,b in pairs)]
 return out
def levels(y):
 n=y[:,0]
 freq=y[:,1:5]
 gap=np.minimum(freq,n[:,None]-freq).min(1)
 return [(n>=22)&(gap>=k) for k in (1,5,22)]
def summarize(y,good):
 a,b,c=levels(y)
 assert (y[~good]==0).all()
 z=dict(requests=len(y),ready=good.sum(),n=y[:,0].max(),l1=a.sum(),l5=b.sum(),l22=c.sum())
 for j,k in enumerate(flags):z[k]=y[:,j+1].sum()
 for j,(u,v) in enumerate(pairs):
  k=flags[u]+flags[v]
  gap=y[:,j+5];diff=b&(gap>0)
  equal=diff&(y[:,u+1]==y[:,v+1])
  assert not (gap[equal]%2).any()
  z[k+'_days']=diff.sum();z[k+'_sum']=gap[b].sum();z[k+'_equal']=equal.sum()
 return z
def combine(rows):
 return {k:(max if k=='n' else sum)(row[k] for row in rows) for k in rows[0]}
