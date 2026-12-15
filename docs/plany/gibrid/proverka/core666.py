"""K669 independent rational support and partial identification."""
from run592 import D,repo,P,read,INPUT,subprocess
from core664 import statuses,NAMES,F,np,pd,Counter,defaultdict,BAD
from itertools import product
from functools import lru_cache
from math import comb
from hashlib import sha256
card='docs/plany/gibrid/kartochki/K669_krug666.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','55fce19bd:'+card],cwd=D)
@lru_cache(None)
def votes(k,u):
 k=int(k);u=int(u)
 assert 0<=u<=16 and 0<=k<=16-u
 a=k+1;b=17-u-k
 # E[p^j(1-p)^(u-j)] as a ratio of two integer beta integrals
 v=w=F()
 for j in range(max(0,8-k),u+1):
  v+=F(comb(u,j)*(17-u)*comb(16-u,k),17*comb(16,k+j))
  w+=F(comb(u,j)*a**j*b**(u-j),(a+b)**u)
 assert 0<=v<=1 and 0<=w<=1
 return v,w
def synthetic():
 freq=Counter()
 for i in range(1<<16):
  a=bin(i&255).count('1');b=bin(i>>8).count('1')
  for design,hide in enumerate((True,a>=4,b>=4)):
   k,n=(a,8) if hide else (a+b,16)
   freq[design,n,k,a+b]+=1
 cells=defaultdict(Counter)
 for (design,n,k,m),count in freq.items():
  g=cells[design,n,k];mass=F(count,17*comb(16,m));truth=int(m>=8)
  v,w=votes(k,16-n)
  for key,val in zip(['mass','actual','v','w','v_error','w_error'],[1,truth,v,w,(v-truth)**2,(w-truth)**2]):
   g[key]+=val*mass
  g['config']+=count
 totals=[]
 for j in range(3):
  total=Counter()
  gap=[]
  for (design,n,k),g in cells.items():
   if design!=j:continue
   total.update(g)
   gap.append(abs(g['v']-g['actual'])/g['mass'])
  assert total['mass']==1 and total['actual']==F(9,17) and total['config']==65536
  assert bool(max(gap))==(j==2)
  assert j==2 or total['v_error']<=total['w_error']
  totals.append(dict(design=j,**total,max_gap=max(gap)))
 return totals,cells
def limits(row):
 known=row>=0
 K=int(np.sum(row==1));M=int(np.sum(row<0))
 lo=K-(row==1).astype(int)>=8
 hi=K+M-(row!=0).astype(int)>=8
 C=np.full(17,M==0)
 S=known&(lo==hi)
 assert np.all(C<=S) and np.all(S<=known)
 a=sum((row==0)&lo);b=sum((row!=1)&hi)
 values=[(17-z)*int(z>=8) for z in range(K,K+M+1)]
 j=min(values);t=max(values)
 assert 0<=a<=j<=t<=b<=17
 vals=[]
 for i in range(17):
  if not known[i]:
   vals.append(None);continue
  v,w=votes(K-int(row[i]),M)
  if S[i]:assert v==w==int(lo[i])
  vals.append((v,w))
 return np.column_stack((C,S,known,np.ones(17,bool))),vals,(K,M,a,b,j,t)
def past(raw,end):
 d,x=statuses(raw,end)
 return d[-1],x[-1],limits(x[-1])
def eligible(frame,days,h):
 ok=np.zeros((len(days),17),bool)
 for i,t in enumerate(NAMES):
  g=frame[frame.ticker==t].sort_values('date')
  d=g.date.to_numpy('datetime64[D]');q=g.rv.to_numpy(float)
  idx=days.searchsorted(d[:-h])
  np.testing.assert_array_equal(days[idx],d[:-h])
  ok[idx,i]=(q[h:]>0)&((d[h:]!=BAD)|(t!='IRAO'))
 return ok
def save(tag,rows):
 pd.DataFrame([{k:float(v) if isinstance(v,F) else v for k,v in r.items()} for r in rows]).to_csv(D/(tag+'666.csv'),index=False,mode='x')
