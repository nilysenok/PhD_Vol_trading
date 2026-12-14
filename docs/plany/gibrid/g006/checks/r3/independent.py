"""Independent R3 exact rational states/means/projections; no executor imports."""
from fractions import Fraction
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
QCOL=['ticker','date','F','G','f1','g1','f5','g5'];NAMES=['F','G','f1','g1','f5','g5'];PRIOR=Fraction(17)
def frac(x):return Fraction.from_float(float(x))
def sign(x):return int(x>0)-int(x<0)
def states(row):return sign(frac(row.F)-frac(row.G)),sign(frac(row.f1)*frac(row.g1)-frac(row.f5)*frac(row.g5))
def clipped(x,lo,hi):return max(lo,min(hi,x))
def decimal(x):return Decimal(x.numerator)/Decimal(x.denominator)
def exactsum(values):
 if not values:return Fraction(0)
 while len(values)>1:values=[values[i]+values[i+1] if i+1<len(values) else values[i] for i in range(0,len(values),2)]
 return values[0]
def stats(rows,paper):
 values=[frac(row.rv)/frac(row.F) for row in rows];own=[v for row,v in zip(rows,values) if row.ticker==paper];return len(values),exactsum(values),len(own),exactsum(own)
def ratio(n,S,k,r):
 U=(S+PRIOR)/(n+PRIOR);T=U if k==0 else (r+PRIOR*U)/(k+PRIOR);return U,T

def predict(query,history):
 assert list(query.columns)==QCOL,'QUERY must contain no target or maturity fields';assert not query.duplicated(['ticker','date']).any();assert not history.duplicated(['ticker','date']).any();assert np.isfinite(query[NAMES]).all().all() and query[NAMES].gt(0).all().all()
 out=query.copy().reset_index(drop=True);result=[]
 for quarter,ix in out.groupby(out.date.dt.to_period('Q'),sort=True).indices.items():
  tau=quarter.start_time;train=history.loc[history.date.lt(tau)&history.tp.lt(tau)].copy();assert np.isfinite(train[['rv']+NAMES]).all().all() and train[['rv']+NAMES].gt(0).all().all()
  rows=list(train.itertuples(index=False));state=[states(row) for row in rows];cache={};moment_cache={}
  def getstats(selected,key,paper):
   if key not in moment_cache:
    values=[(v.ticker,frac(v.rv)/frac(v.F)) for v in selected];moment_cache[key]=(len(values),exactsum([v for _,v in values]),values)
   N,S,values=moment_cache[key];own=[v for t,v in values if t==paper];return N,S,len(own),exactsum(own)
  for i in ix:
   row=out.iloc[i];s,a=states(row);key=(row.ticker,s,a)
   if key not in cache:
    parent=[v for v,st in zip(rows,state) if st[0]==s];child=[v for v,st in zip(rows,state) if st==(s,a)];N0,S0,n0,r0=getstats(parent,(s,),row.ticker);N1,S1,n1,r1=getstats(child,(s,a),row.ticker);assert N1<=N0 and n1<=n0
    U0,T0=ratio(N0,S0,n0,r0);U1,T1=ratio(N1,S1,n1,r1)
    expected_global=Fraction(0) if N1==0 else N1*S0/N0;Ustar=(expected_global+PRIOR)/(N1+PRIOR);expected_own=Fraction(0) if n1==0 else n1*r0/n0;Tstar=Ustar if n1==0 else (expected_own+PRIOR*Ustar)/(n1+PRIOR)
    cache[key]=(N0,n0,N1,n1,T0,T1,Tstar)
   N0,n0,N1,n1,T0,T1,Tstar=cache[key];F,G=frac(row.F),frac(row.G);allpred=[frac(row[k]) for k in NAMES];lo0,hi0=min(F,G),max(F,G);lo1,hi1=min(allpred),max(allpred);m0,m1,mstar=F*T0,F*T1,F*Tstar
   P00,P01=clipped(m0,lo0,hi0),clipped(m0,lo1,hi1);P10,P11=clipped(m1,lo0,hi0),clipped(m1,lo1,hi1);W0,W1=clipped(mstar,lo0,hi0),clipped(mstar,lo1,hi1)
   with localcontext() as context:
    context.prec=60;benefit=(1-decimal(F/G))*decimal(T0)+decimal(F/G).ln();u=int(benefit>0) if s!=0 and N0 else 0
   result.append(dict(_i=i,quarter=quarter.quarter,s=s,a=a,N0=N0,n0=n0,N1=N1,n1=n1,m0=float(m0),m1=float(m1),mstar=float(mstar),P00=float(P00),P01=float(P01),P10=float(P10),P11=float(P11),W0=float(W0),W1=float(W1),D0=float(G if u else F),u=u,upper=hi1>hi0,lower=lo1<lo0,either=(hi1>hi0 or lo1<lo0),change0=P00!=P01,change1=P10!=P11))
 if len(out)==0:return out
 values=pd.DataFrame(result).set_index('_i').reindex(range(len(out)))
 for c in values:out[c]=values[c].to_numpy()
 return out

def join_quotes(raw):
 """raw[h]=(K14frame,K11frame), before any short-outcome filter."""
 for h,(a,b) in raw.items():
  assert not a.duplicated(['ticker','date']).any() and not b.duplicated(['ticker','date']).any();pd.testing.assert_frame_equal(a[['ticker','date']].reset_index(drop=True),b[['ticker','date']].reset_index(drop=True),check_exact=True)
 long=raw[22][0];long=long.loc[long.rv.gt(0)].copy().reset_index(drop=True);other=raw[22][1].set_index(['ticker','date']);query=long[['ticker','date']].copy();query['F']=long.f.to_numpy();query['G']=other.loc[pd.MultiIndex.from_frame(query[['ticker','date']]),'f'].to_numpy()
 for h in (1,5):
  for model,j in [('f',0),('g',1)]:
   source=raw[h][j];keys=pd.MultiIndex.from_frame(query[['ticker','date']]);indexed=source.set_index(['ticker','date']);assert keys.isin(indexed.index).all(),'missing current short forecast';query[f'{model}{h}']=indexed.loc[keys,'f'].to_numpy()
 assert len(query)==len(long) and np.isfinite(query[NAMES]).all().all() and query[NAMES].gt(0).all().all();facts=long[['ticker','date','tp','rv']];return query[QCOL],facts

def check_calendar(raw,calendar):
 assert not calendar.duplicated(['ticker','date']).any()
 for h,pair in raw.items():
  pd.testing.assert_frame_equal(pair[0][['ticker','date','tp','rv']].reset_index(drop=True),pair[1][['ticker','date','tp','rv']].reset_index(drop=True),check_exact=True)
  for p in pair:
   assert not p.duplicated(['ticker','date']).any();assert np.isfinite(p[['rv','f']]).all().all() and p.f.gt(0).all()
   for paper,g in p.groupby('ticker'):
    c=calendar.loc[calendar.ticker.eq(paper)].sort_values('date');date=c.date.to_numpy();pos=np.searchsorted(date,g.date.to_numpy());assert (pos+h<len(c)).all();np.testing.assert_array_equal(date[pos],g.date.to_numpy());np.testing.assert_array_equal(date[pos+h],g.tp.to_numpy());np.testing.assert_array_equal(c.rv.to_numpy()[pos+h],g.rv.to_numpy())
 # Target dates are audit-only; join forecast-origin keys, not labels.
 long=raw[22][0];keys=pd.MultiIndex.from_frame(long[['ticker','date']]);tp={h:raw[h][0].set_index(['ticker','date']).loc[keys,'tp'].to_numpy() for h in (1,5)}
 assert (long.date.to_numpy()<tp[1]).all() and (tp[1]<tp[5]).all() and (tp[5]<long.tp.to_numpy()).all()
