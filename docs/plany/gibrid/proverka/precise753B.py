from core753 import *
from fractions import Fraction
from collections import Counter
import mpmath as mp
mp.mp.dps=66
SCALE=10**190
def locate(s,p,attrs,fixed,horizons):
 days=len(p);kmax=max(horizons)
 suffix=[1]*(days+1)
 for t in range(days,0,-1):suffix[t-1]=suffix[t]*p[t-1].denominator
 den=suffix[0];out={h:[0]*27 for h in horizons}
 f=[[1]+[0]*(kmax-1)]
 spent=[];start=0;z=1
 def push(h,t,value,g,m):
  r=out[h]
  for col in attrs[s+t][1]:r[col]+=value
  r[19]+=g;r[20]+=m
 for t,frac in enumerate(p,1):
  a,b=frac.numerator,frac.denominator
  fail=b-a
  if attrs[s+t][0]!=attrs[s+t-1][0]:
   start=t;z=1
  factor=a*suffix[t]
  for h in horizons:
   if t<h:continue
   c=f[t-1][h-1]
   g=f[t-3][h-1]*spent[-2]*spent[-1] if t>=3 else 0
   m=f[start-1][h-1]*z if start else 0
   push(h,t,c*factor,g*factor,m*factor)
  z*=fail;spent.append(fail)
  g=f[-1]
  f.append([g[0]*fail]+[g[k]*fail+g[k-1]*a for k in range(1,kmax)])
 for h,r in out.items():
  tail=sum(f[-1][:h]);r[26]=tail
  b=fixed[h]-s;a=fixed[h-1]-s
  push(h,b,tail,tail*int(b-a>=3),tail*int(attrs[s+b][0]!=attrs[s+a][0]))
  assert sum(r[:7])==sum(r[7:19])==den and min(r)>=0 and max(r)<=den
 return out,den
def features(s,cal,cut,horizons=H):
 u=np.unique(np.concatenate([t[t<cut] for t in cal]))
 counts=[int(t.searchsorted(cut)) for t in cal];N=len(u);ni=len(cal)
 if not N:raise ValueError('empty training history')
 grid=np.arange(u.min(),cut)
 kind=lambda d:weekday(d)+7*fest(d)
 trials=np.bincount(kind(grid),minlength=14).tolist()
 opened=np.bincount(kind(u),minlength=14).tolist()
 dates=np.arange(s.min(),s.max()+111)
 dates0=dates.tolist()
 active=(weekday(dates)<5)&~fest(dates)
 flat=np.column_stack([np.eye(7,dtype=int)[weekday(dates)],np.eye(12,dtype=int)[month(dates)%12],(weekday(dates)==4)&(number(dates)<=7),civil(dates),civil(dates).sum(1)>1])
 ids=[0,1,2,3,4,5,6,*range(7,19),21,22,23,24,25]
 attrs={d:(int(m),[ids[j] for j in np.flatnonzero(row)]) for d,m,row in zip(dates0,month(dates),flat)}
 choices=dates[active].tolist()
 gridcode=kind(dates).tolist()
 bank=[]
 for n,mul in sorted(Counter(counts).items()):
  alpha=Fraction(n*ni*N+22*sum(counts),ni*N*(N+22))
  prob=[alpha*Fraction(2*a+1,2*b+2) for a,b in zip(opened,trials)]
  seq=[prob[k] for k in gridcode];rows={h:[] for h in horizons}
  for first in s.tolist():
   j=first-dates0[0]
   fixed=[first]+[d for d in choices if d>first][:max(horizons)]
   d,den=locate(first,seq[j+1:j+67],attrs,fixed,horizons)
   for h in horizons:
    rows[h].append([(x*SCALE+den//2)//den for x in d[h]])
  bank.append((mul,rows))
 return {h:[(m,r[h]) for m,r in bank] for h in horizons}
def gram(parts):
 k=len(parts);a=mp.matrix(k+25);n=len(parts[0][1]);sums=[0]*25
 mixed=overlap=tail=0
 for i,(mul,rows) in enumerate(parts):
  cols=list(zip(*rows))
  a[i,i]=n
  for x in rows:
   tail=max(tail,x[26])
   mixed+=mul*(sum(v>SCALE//10**12 for v in x[22:25])>=2)
   overlap+=mul*(x[25]>SCALE//10**12)
  for j,c in enumerate(cols[:25]):
   sums[j]+=sum(c)*mul
   a[i,k+j]=a[k+j,i]=mp.sqrt(mul)*sum(c)/SCALE
   for l,b in enumerate(cols[:j+1]):
    a[k+j,k+l]+=mp.mpf(mul*sum(t*u for t,u in zip(c,b)))/(SCALE*SCALE)
    a[k+l,k+j]=a[k+j,k+l]
 return a,sums,dict(mixed=mixed,overlap=overlap,tail=mp.mpf(tail)/SCALE)
def eigen(a,n,extra):
 e,v=mp.eigsy(a)
 peak=max(a[i,i] for i in range(a.rows))
 err=mp.norm(a*v-v*mp.diag(e),mp.inf)/peak
 assert err<mp.mpf('1e-30')
 cutoff=mp.mpf('1.e-18')*max(e[e.rows-1],n if extra else 0)
 top=[i for i in range(e.rows) if e[i]>cutoff]
 return len(top)+(extra if n>cutoff else 0),e,v,top,err
def projection(parts):
 a,sums,shared=gram(parts)
 n=len(parts[0][1]);m=sum(x for x,_ in parts);N=n*m
 k=len(parts);ext=m-k
 rank,_,_,_,err=eigen(a,n,ext)
 out=[]
 for j in range(22,25):
  col=k+j
  sub=[i for i in range(a.rows) if i!=col]
  b=mp.matrix([[a[t,u] for u in sub] for t in sub])
  cross=mp.matrix([a[t,col] for t in sub])
  r,e,v,top,w=eigen(b,n,ext);err=max(w,err)
  coef=v.T*cross
  rms2=(a[col,col]-mp.fsum(coef[i]**2/e[i] for i in top))/N
  assert rms2>=-mp.mpf('1e-38')
  rms=mp.sqrt(max(0,rms2)) if rank!=r else mp.mpf(0)
  if rank!=r and rms<mp.mpf('1e-6'):
   t=mp.matrix([coef[i]/e[i] if i in top else 0 for i in range(e.rows)])
   rem=v.T*(cross-b*v*t)
   assert max(abs(rem[i]) for i in top)<mp.mpf('1e-30')
  out.append(dict(rank=rank,without=r,rms=rms,mean=mp.mpf(sums[j])/(N*SCALE),square=a[col,col]/N,**shared))
 return out,err
