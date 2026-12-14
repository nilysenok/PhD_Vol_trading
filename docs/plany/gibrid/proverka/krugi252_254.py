"""Independent K255–257 centered mature residual quantiles and tail rates."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
UNIVERSE=core.binding.UNIVERSE
RULES={n:('P5','P22','P63') for n in (252,253,254)}
metrics.old.RULES.update(RULES)

def complete(history,universe=UNIVERSE):
 p=history[['ticker','tp']].copy()
 if p.duplicated(['ticker','tp']).any():raise ValueError('Repeated paper on target date')
 assert p.ticker.isin(universe).all()
 p['z']=np.log(history.rv.to_numpy()/history[BASE].to_numpy())
 table=p.pivot(index='tp',columns='ticker',values='z').reindex(columns=list(universe)).sort_index()
 table=table.loc[np.isfinite(table.to_numpy()).all(axis=1)]
 value=table.to_numpy();return table.index,value-np.median(value,axis=1)[:,None]

def window_features(value,n):
 q10,q25,q50,q75,q90=np.quantile(value,[.1,.25,.5,.75,.9],axis=0)
 if n==252:x=np.column_stack([q75-q25,q90-q10,q90-q75])
 elif n==253:x=np.column_stack([q75+q25-2*q50,q90+q10-2*q50,(q90-q75)-(q25-q10)])
 elif n==254:
  high=value>q75+1.5*(q75-q25);low=value<q25-1.5*(q75-q25)
  x=np.column_stack([high.mean(axis=0),low.mean(axis=0),(high|low).mean(axis=0)])
 else:raise ValueError(n)
 return x-x.mean(axis=0)

def features(history,query,n,universe=UNIVERSE):
 dates,value=complete(history,universe);pos=dates.searchsorted(query.date,side='left')
 own=np.array([universe.index(t) for t in query.ticker]);result=np.zeros((len(query),3))
 for count in np.unique(pos):
  if count<22:continue
  x=window_features(value[max(0,count-63):count],n);ix=np.flatnonzero(pos==count)
  result[ix]=x[own[ix]]
 return result

def forecasts(period,h,n):
 base=old.frozen(period,h);x=features(old.frozen(period,1),base,n);out={}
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
