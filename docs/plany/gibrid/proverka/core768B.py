from core765 import U,NAMES,H,np,BAD,prices,label
from fractions import Fraction
from math import factorial,prod
from functools import lru_cache
import pandas as pd
sigma=tuple(2*(bin(i).count('1')%2)-1 for i in range(8))
fac=[factorial(i) for i in range(51)]
signals=dict(a=50,d=51,t=52)
fx=('CNYRUB_TOM','RGBI','IMOEX')
def terms(count):
 a=min(count[i] for i,t in enumerate(sigma) if t==1)
 b=min(count[i] for i,t in enumerate(sigma) if t==-1)
 for t in range(-a,b+1):
  z=[k+t*s for k,s in zip(count,sigma)]
  yield t,fac[sum(count)]//prod(fac[k] for k in z)
@lru_cache(maxsize=16384)
def moment(count):
 pairs=list(terms(count));n=sum(count)
 if len(pairs)==1:return 0,0
 z=-Fraction(sum(t*w for t,w in pairs),n*sum(w for _,w in pairs))
 return len(pairs)-1,round(z*U)
def channels(seq):
 rows=[[0]*8 for _ in range(5)]
 for i,z in enumerate(seq):
  if z is None:continue
  C,B,A,I,P=z
  for r,b in enumerate((A,I,P)):rows[r][4*C+2*B+b]+=1
  if i<2 or seq[i-1] is None or seq[i-2] is None:continue
  c,_,_,a,_=seq[i-2];b=seq[i-1][1]
  rows[3][4*c+2*b+I]+=1;rows[4][4*C+2*b+a]+=1
 fields=[]
 for counts in rows:fields+=counts+list(moment(tuple(counts)))
 diff=lambda j,k:fields[j]-fields[k] if fields[j-1]*fields[k-1] else 0
 return fields+[fields[9],diff(19,29),diff(39,49)]
def market(day,external,stocks):
 blank=[[0]*53 for _ in stocks]
 if day==BAD or external is None:return blank
 result=[]
 totals=[(sum(r is not None for r in tick),sum(r is not None and r<0 for r in tick)) for tick in zip(*stocks)]
 for record in stocks:
  seq=[]
  for r,(n,b),x in zip(record,totals,external):
   if r is None or n<10 or x is None:seq.append(None);continue
   I=int(r<0);P=int(2*(b-I)>n-1)
   seq.append((*x,I,P))
  result.append(channels(seq))
 return result
def query(hs,s):
 z=np.zeros((len(s),len(hs),53),dtype='<i8')
 for i,(ds,val) in enumerate(hs):
  ix=ds.searchsorted(s)-1;ok=ix>=0
  z[ok,i]=val[ix[ok]]
 return z
def limits(year):
 if year not in [2016,2018]:raise ValueError(year)
 return [(key,op,str(d.date())) for key in ['begin','end'] for op,d in [('>=',pd.Timestamp(2014,1,1)),('<',pd.Timestamp(year+1,1,1))]]
def external(grids):
 dates=sorted(set.intersection(*(set(g.index) for g in grids)))
 vals=np.stack([g.loc[dates].to_numpy() for g in grids],axis=2)
 diff=np.diff(vals,axis=1)
 mask=np.isfinite(diff).all(2)
 signs=(diff*np.array([1,-1,-1])>0).astype(int).tolist()
 return {np.datetime64(d,'D'):[tuple(a) if v else None for a,v in zip(sig,row)] for d,sig,row in zip(dates,signs,mask)}
def aligned(cal,ext,days):
 res=[[] for _ in cal]
 for d in days:
  p=market(d,ext.get(d),[a.get(d,[None]*50) for a in cal])
  for i,t in enumerate(cal):
   if d in t:res[i].append(p[i])
 return [(np.array(list(a)),np.array(z,dtype='<i8')) for a,z in zip(cal,res)]
def grid(f):
 b=f.begin;e=f.end
 assert b.is_unique and (e>=b).all() and (e<b+pd.Timedelta(minutes=10)).all()
 d=b.dt.normalize()
 assert d.equals(e.dt.normalize()) and b.dt.tz is None
 assert np.isfinite(f.close).all() and (f.close>0).all()
 slot=(b-d)/pd.Timedelta(minutes=10)-60
 w=f.assign(date=d,slot=slot).loc[slot.between(0,50)&(slot%1==0)].sort_values(['date','slot'])
 g=w.pivot(index='date',columns='slot',values='close').reindex(columns=np.arange(51))
 return g,''.join(f'{r.date.date()}|{int(r.slot)}|{float(r.close).hex()}\n' for r in w.itertuples()).encode()
