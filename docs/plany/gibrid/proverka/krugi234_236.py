"""Independent K237–239 adaptive peer groups on complete mature dates."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
UNIVERSE=core.binding.UNIVERSE
RULES={n:('P5','P22','P63') for n in (234,235,236)}
metrics.old.RULES.update(RULES)

def peer_mean(level,risk):
 level=np.asarray(level,float);risk=np.asarray(risk,float)
 distance=abs(level[:,:,None]-level[:,None,:]);size=level.shape[1]
 scale=distance.sum(axis=2)/(size-1)
 ratio=np.divide(distance,scale[:,:,None],out=np.zeros_like(distance),where=scale[:,:,None]>0)
 weight=np.exp(-ratio);weight[:,np.arange(size),np.arange(size)]=0.
 return np.sum(weight*risk[:,None,:],axis=2)/weight.sum(axis=2)

def history_table(history,n,universe=UNIVERSE):
 p=history[['ticker','tp']].copy()
 if p.duplicated(['ticker','tp']).any():raise ValueError('Repeated paper on complete target date')
 assert p.ticker.isin(universe).all()
 p['r']=np.clip(history.rv.to_numpy()/history[BASE].to_numpy(),.125,8.)
 if n==234:p['s']=np.log(history[BASE].to_numpy())
 elif n==235:p['s']=np.log(history.f_harj.to_numpy()/history.L.to_numpy())
 elif n==236:p['s']=((history.state.to_numpy(int)&3)>0).astype(float)
 else:raise ValueError(n)
 r=p.pivot(index='tp',columns='ticker',values='r').reindex(columns=list(universe)).sort_index()
 level=p.pivot(index='tp',columns='ticker',values='s').reindex(index=r.index,columns=list(universe))
 valid=np.isfinite(r.to_numpy()).all(axis=1)&np.isfinite(level.to_numpy()).all(axis=1)
 r=r.loc[valid];level=level.loc[valid]
 risk=r.rolling(63,min_periods=1).mean().to_numpy()
 average=level.rolling(63,min_periods=1).mean().to_numpy()
 Q=peer_mean(average,risk);G=np.tile(risk.mean(axis=1)[:,None],(1,len(universe)))
 Q[:21]=1.;G[:21]=1.
 return r.index,Q,G

def correction(history,query,n,m,universe=UNIVERSE):
 dates,Q,G=history_table(history,n,universe)
 pos=dates.searchsorted(query.date,side='left');own=np.array([universe.index(t) for t in query.ticker])
 q=np.vstack([np.ones((1,len(universe))),Q])[pos,own]
 g=np.vstack([np.ones((1,len(universe))),G])[pos,own]
 return q,g,np.log((m*q+22)/(m*g+22))

def forecasts(period,h,n):
 base=old.frozen(period,h);out={}
 for rule in RULES[n]:
  p=base.copy();p['Qpeer'],p['Gpeer'],p['B']=correction(base,base,n,int(rule[1:]))
  p[f'H{n}_{rule}']=old.old.old.forecast(p,p.B.to_numpy());out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'Qpeer','Gpeer','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
