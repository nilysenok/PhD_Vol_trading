"""Independent K225–227 complete-date relative error calibration."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
UNIVERSE=core.binding.UNIVERSE
RULES={n:('P5','P22','P63') for n in (222,223,224)}
metrics.old.RULES.update(RULES)

def relative(history,n,universe=UNIVERSE):
 p=history[['ticker','tp']].copy();p['u']=history.rv.to_numpy()/history[BASE].to_numpy()
 if p.duplicated(['ticker','tp']).any():raise ValueError('Repeated paper on target date')
 assert p.ticker.isin(universe).all() and np.isfinite(p.u).all() and p.u.gt(0).all()
 table=p.pivot(index='tp',columns='ticker',values='u').reindex(columns=list(universe)).sort_index()
 table=table.loc[np.isfinite(table.to_numpy()).all(axis=1)]
 if n==222:r=(len(universe)*table).div(table.sum(axis=1),axis=0)
 elif n==223:r=2*table.rank(axis=1,method='average')/(len(universe)+1)
 elif n==224:
  value=table.to_numpy();r=table.copy()
  for j in range(len(universe)):r.iloc[:,j]=value[:,j]/np.median(np.delete(value,j,axis=1),axis=1)
 else:raise ValueError(n)
 return r.clip(lower=.25,upper=4)

def correction(history,query,n,m,universe=UNIVERSE):
 r=relative(history,n,universe);end=np.arange(1,len(r)+1);start=np.maximum(0,end-m);count=end-start
 # Producer's declared arithmetic contract: add prior before subtracting prefixes.
 total=np.vstack([np.zeros((1,len(universe))),np.cumsum(r.to_numpy(),axis=0)])
 v=(22+total[end]-total[start])/(22+count)[:,None]
 log=np.log(v);B=log-log.mean(axis=1,keepdims=True)
 pos=r.index.searchsorted(query.date,side='left');own=np.array([universe.index(t) for t in query.ticker])
 N=np.r_[0,count][pos]
 V=np.vstack([np.ones((1,len(universe))),v])[pos,own]
 b=np.vstack([np.zeros((1,len(universe))),B])[pos,own]
 return N,V,b

def forecasts(period,h,n):
 base=old.frozen(period,h);out={}
 for rule in RULES[n]:
  p=base.copy();p['N'],p['Vrel'],p['B']=correction(base,base,n,int(rule[1:]))
  p[f'H{n}_{rule}']=old.old.old.forecast(p,p.B.to_numpy());out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'N','Vrel','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
