"""Restore own K596 predictions from frozen paths/parameters, no duplicate forecast files."""
from math import fsum
import hashlib
import numpy as np,pandas as pd
import core593 as core,inputs593 as inp
import run593 as experiment
OUT=inp.ROOT/'proverka'

def history(year):
 inp.HISTORY_ALLOWED=True;end=f'{year}-12-31'
 price=inp.read_prefix(inp.PRICE,['ticker','date','rv','jump','bv'],'date',end,True).sort_values(['ticker','date']).reset_index(drop=True)
 stored=pd.read_csv(OUT/f'states593_{year}.csv',float_precision='round_trip');stored.day=pd.to_datetime(stored.day);manifest=pd.read_csv(OUT/'input593.csv').set_index(['end','ticker'])
 result={}
 for ticker in inp.TICKERS:
  frame=price[price.ticker.eq(ticker)].reset_index(drop=True);assert inp.sha(frame)==manifest.loc[(end,ticker),'source_sha']
  tab=stored[stored.ticker.eq(ticker)].reset_index(drop=True);dates=pd.DatetimeIndex(frame.date);assert np.array_equal(dates.to_numpy(),tab.day.to_numpy())
  n=len(frame);rv=frame.rv.to_numpy(float);B=np.full(n,np.nan);fallback=B.copy();acc=B.copy();total=np.full(n,-1,np.int8);positive=[]
  for i,date in enumerate(dates):
   if np.isfinite(rv[i]) and rv[i]>0 and not(ticker=='IRAO' and date==inp.BAD):positive.append(rv[i])
   if positive:fallback[i]=fsum(positive)/len(positive)
   if i>=21:
    w=rv[i-21:i+1]
    if np.isfinite(w).all() and (w>0).all() and not(ticker=='IRAO' and inp.BAD in dates[i-21:i+1]):
     B[i]=float(np.mean(w));a=float(np.mean(w[-5:]));b=float(np.mean(w[:-5]));acc[i]=(a-b)/(a+b);R=[int(v) for v in np.rint(w*1e12)];total[i]=int(17*sum(R[-5:])>5*sum(R[:-5]))
  active=np.isfinite(B);np.testing.assert_array_equal(active,tab.Bactive.to_numpy(bool))
  result[ticker]=dict(frame=frame,dates=dates,rv=rv,B=B,fallback=fallback,A=acc,t=total,raw=tab[[f'x{i}' for i in range(26)]].to_numpy(float),supported=active&tab.geometry.to_numpy(bool))
 return result

def model(params,branch,cut,h):
 rows=params[(params.branch==branch)&(params.cut==str(cut.date()))&(params.h==h)];assert len(rows)==8
 out={}
 for row in rows.itertuples():
  if row.rule in ('R','T'):out[row.rule]=np.array([getattr(row,'b'+str(i)) for i in range(23 if row.rule=='R' else 25)])
  else:out[row.rule]=row.b0
 return out

def independent_issue(query,params):
 # Separate forward arithmetic from the first vectorised implementation.
 use=query['supported']&query['active'];base=query['B'];out={'B':base.copy()}
 for rule in ('R','T'):
  p=base.copy();a=np.sum(query[rule]*params[rule][None,None,:],axis=-1);p[use]=base[use]*np.exp(a[use]);out[rule]=p
 for rule,parent,column in [('L1','R',0),('D1','R',3),('L2','R',1),('D2','R',4),('L3','T',2),('D3','T',5)]:
  p=out[parent].copy();C=query['C'][...,column];good=use&(C!=0);p[good]=out[parent][good]*np.exp(params[rule]*C[good]);out[rule]=p
 return out

def restore():
 params=pd.read_csv(OUT/'params593.csv',float_precision='round_trip');frozen=pd.read_csv(OUT/'freeze593.csv');result={};states={};queries={}
 for branch,year in [('full',2016),('test',2018)]:
  hst=history(year);states[branch]=hst;all_days=pd.DatetimeIndex(sorted(set().union(*(set(s['dates']) for s in hst.values()))))
  own=frozen[frozen.branch.eq(branch)]
  for block,h in own[['block','h']].drop_duplicates().itertuples(index=False,name=None):
   start=pd.Period(block,freq='Q').start_time if 'Q' in block else pd.Timestamp(block+'-01-01');end=pd.Period(block,freq='Q').end_time.normalize() if 'Q' in block else pd.Timestamp(block+'-12-31');days=all_days[(all_days>=start)&(all_days<=end)]
   q=inp.query(hst,days,h,False);beta=model(params,branch,start,h);pred=experiment.issue(q,beta);second=independent_issue(q,beta);queries[branch,block,h]=q
   for rule,p in pred.items():
    row=own[own.block.eq(block)&own.h.eq(h)&own.rule.eq(rule)].iloc[0];digest=hashlib.sha256(np.asarray(p,dtype='<f8').tobytes()).hexdigest();assert digest==row.sha256,('own frozen SHA',branch,block,h,rule)
    assert (abs(p-second[rule])<=1e-14+1e-10*abs(p)).all();result[branch,block,h,rule]=(days,p)
 print('PASS own693090 frozen bytes restored; independent separate forward calculator in tolerance; no primary data read yet',flush=True)
 return result,states,queries
