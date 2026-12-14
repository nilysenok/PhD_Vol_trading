"""Independent K456R full Decimal60 source-to-B; run only after ready signal."""
from pathlib import Path
from functools import lru_cache
from decimal import Decimal,localcontext
import importlib.util
import shutil
import numpy as np
import pandas as pd

def load(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=load('krugi453_455');exact=load('precision453_decimal');D=Decimal;ZERO=D(0)

@lru_cache(None)
def levels(period):
 stop=pd.Timestamp(old.source.old.bars.ENDS[period])+pd.Timedelta(days=1)
 with localcontext() as ctx:
  ctx.prec=60;first_manifest=len(exact.MANIFEST);indices=exact.exact_indices(stop);out={}
  for ticker in old.source.old.bars.TICKERS:
   common=indices.loc[indices.index.intersection(exact.stock_calendar(ticker,stop))];out[ticker]=exact.signals(common)
   print('PASS Decimal60 sector source',period,ticker,len(common),flush=True)
  for row in exact.MANIFEST[first_manifest:]:row.update(period=period,end_exclusive=str(stop))
 return out

def design(query,tables,h):
 x=np.full((len(query),3),ZERO,dtype=object)
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  table=tables[ticker];values=table.to_numpy(dtype=object);days=table.index;prefix=np.vstack([np.full((1,3),ZERO,dtype=object),np.cumsum(values,axis=0)])
  for i in ix:
   t=query.date.iloc[i];pos=days.searchsorted(t,side='left')
   if pos>=h and (t-days[pos-1]).days<=7:x[i]=(prefix[pos]-prefix[pos-h])/D(h)
 return x

def predict(p,x,ks=(5,22,63),query_mask=None,history_mask=None):
 """Independent chronological updates and Decimal Gauss solves, no double X."""
 assert x.shape==(len(p),3)
 enabled=np.ones(len(p),dtype=bool) if history_mask is None else np.asarray(history_mask,bool)
 queried=np.ones(len(p),dtype=bool) if query_mask is None else np.asarray(query_mask,bool)
 ids=np.flatnonzero(enabled);order=ids[np.argsort(p.tp.to_numpy()[ids],kind='stable')];cursor=0
 def fresh():return [[ZERO for j in range(3)] for i in range(3)],[ZERO]*3
 H,g=fresh();local={t:fresh() for t in p.ticker.unique()};answer={k:(np.zeros(len(p)),np.zeros((len(p),3))) for k in ks}
 target=p.tp.to_numpy();rv=p.rv.to_numpy();F=p[old.BASE].to_numpy();names=p.ticker.to_numpy();limit=D(2).ln()
 for date,rows in p.groupby('date',sort=True).indices.items():
  rows=np.asarray(rows);rows=rows[queried[rows]]
  if len(rows)==0:continue
  while cursor<len(order) and target[order[cursor]]<np.datetime64(date):
   i=order[cursor];v=x[i];y=min(D(8),max(D(1)/D(8),D.from_float(float(rv[i]))/D.from_float(float(F[i]))))-D(1);lh,lg=local[names[i]]
   for j in range(3):
    term=v[j]*y;g[j]+=term;lg[j]+=term
    for k2 in range(3):
     term=v[j]*v[k2];H[j][k2]+=term;lh[j][k2]+=term
   cursor+=1
  assert cursor==0 or target[order[cursor-1]]<np.datetime64(date)
  common=exact.solve([[H[i][j]+(D(17) if i==j else ZERO) for j in range(3)] for i in range(3)],g)
  for row in rows:
   lh,lg=local[names[row]]
   for k in ks:
    beta=exact.solve([[lh[i][j]+(D(k) if i==j else ZERO) for j in range(3)] for i in range(3)],[lg[i]+D(k)*common[i] for i in range(3)])
    B=min(limit,max(-limit,sum((v*b for v,b in zip(x[row],beta)),ZERO)))
    answer[k][0][row]=float(B);answer[k][1][row]=list(map(float,beta))
 return answer

@lru_cache(None)
def forecasts(period,h,n):
 assert n==453;old.require_gate(n);base=old.source.stream(period,h)
 with localcontext() as ctx:
  ctx.prec=60;X=design(base,levels(period),h);answers=predict(base,X)
 x=np.asarray(X,dtype=float);_,date=old.source.old.features(base,old.history(period,453),h)
 out={}
 for rule in old.RULES[n]:
  k=int(rule[1:]);B,beta=answers[k];p=base.copy();p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(old.DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  old.NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 print('PASS Decimal60 all sources/x/two165/B/forecast',period,h,flush=True)
 return out

def audit():
 old.APPROVED.add(453);old.forecasts=forecasts
 for name in ('SECTOR_NUMERICS_453.csv','SECTOR453_INPUT_AUDIT.csv','BAR453_INPUT_AUDIT.csv','DEEP_NUMERICAL_453.csv','DEEP_NUMERICAL_455.csv','JOINT_VARIANCE_455.csv'):
  path=old.ROOT/'proverka'/name;target=path.with_name(path.stem+'_INITIAL'+path.suffix)
  if path.exists() and not target.exists():shutil.copyfile(path,target)
 old.audit(453)
 pd.DataFrame(exact.MANIFEST).to_csv(old.ROOT/'proverka/DECIMAL453R_INPUT.csv',index=False)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--k456r-approved',action='store_true',required=True);parser.parse_args();audit()
