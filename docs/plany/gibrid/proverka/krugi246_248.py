"""Independent K249–251 causal excursions outside fixed weight endpoints."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (246,247,248)}
metrics.old.RULES.update(RULES)

def signal(history,n):
 left=(history.C*(history.M*history.L+history.D)).to_numpy()
 right=(history.C*(history.M*history.f_harj+history.D)).to_numpy()
 lo=np.minimum(left,right);hi=np.maximum(left,right);rv=history.rv.to_numpy()
 assert np.isfinite(lo).all() and (lo>0).all() and np.isfinite(hi).all()
 direction=(rv>hi).astype(float)-(rv<lo).astype(float)
 if n==246:return direction
 if n==247:return np.clip(np.log(rv/np.clip(rv,lo,hi)),-2,2)
 if n==248:return direction*np.minimum(np.log(hi/lo),2)
 raise ValueError(n)

def features(history,query,n):
 value=signal(history,n);x=np.zeros((len(query),3))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  rows=np.flatnonzero(history.ticker.to_numpy()==ticker)
  rows=rows[np.argsort(history.tp.to_numpy()[rows],kind='stable')]
  if len(rows)==0:continue
  dates=history.tp.to_numpy()[rows]
  assert len(np.unique(dates))==len(dates)
  means=np.column_stack([pd.Series(value[rows]).rolling(k,min_periods=1).mean().to_numpy() for k in (5,22,63)])
  pos=np.searchsorted(dates,query.iloc[ix].date.to_numpy(),side='left')
  x[ix]=np.vstack([np.zeros((1,3)),means])[pos]
 return x

def forecasts(period,h,n):
 base=old.frozen(period,h);x=features(base,base,n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  p[f'H{n}_{rule}']=old.old.old.forecast(p,B);out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
