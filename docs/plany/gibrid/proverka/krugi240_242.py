"""Independent K243–245 current paper beta and mature residual histories."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
UNIVERSE=core.binding.UNIVERSE
RULES={n:('P5','P22','P63') for n in (240,241,242)}
metrics.old.RULES.update(RULES)

def complete(history,universe=UNIVERSE):
 p=history[['ticker','tp']].copy()
 if p.duplicated(['ticker','tp']).any():raise ValueError('Repeated paper on target date')
 assert p.ticker.isin(universe).all()
 p['u']=np.clip(np.log(history.rv.to_numpy()/history[BASE].to_numpy()),-2,2)
 table=p.pivot(index='tp',columns='ticker',values='u').reindex(columns=list(universe)).sort_index()
 return table.loc[np.isfinite(table.to_numpy()).all(axis=1)]

def features(history,query,n,universe=UNIVERSE):
 table=complete(history,universe);u=table.to_numpy();m=(u.sum(axis=1)[:,None]-u)/(len(universe)-1)
 sums_um=pd.DataFrame(u*m).rolling(63,min_periods=1).sum().to_numpy()
 sums_mm=pd.DataFrame(m*m).rolling(63,min_periods=1).sum().to_numpy()
 beta_all=sums_um/(5+sums_mm)
 means={k:tuple(pd.DataFrame(v).rolling(k,min_periods=1).mean().to_numpy() for v in (u,m,u*m,m*m)) for k in (5,22,63)}
 pos=table.index.searchsorted(query.date,side='left');own=np.array([universe.index(t) for t in query.ticker])
 x=np.zeros((len(query),3));betas=np.zeros(len(query))
 for count in np.unique(pos):
  if count==0:continue
  beta=beta_all[count-1]
  rows=np.flatnonzero(pos==count);betas[rows]=beta[own[rows]]
  for j,window in enumerate((5,22,63)):
   W,R,WR,RR=(v[count-1] for v in means[window])
   if n==240:value=W-beta*R
   elif n==241:value=beta*R
   elif n==242:value=WR-beta*RR
   else:raise ValueError(n)
   x[rows,j]=value[own[rows]]
 return x,betas

@lru_cache(None)
def design(period,h,n):return features(old.frozen(period,1),old.frozen(period,h),n)

def forecasts(period,h,n):
 base=old.frozen(period,h);x,betas=design(period,h,n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['beta']=betas
  p[f'H{n}_{rule}']=old.old.old.forecast(p,B);out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B','beta'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
