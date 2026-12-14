"""Independent K231–233 state-conditional paper weight updates."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (228,229,230)}
metrics.old.RULES.update(RULES)

def groups(frame,n):
 state=frame.state.to_numpy(int)
 if n==228:return state&1
 if n==229:return state&2
 if n==230:return state
 raise ValueError(n)

def lookup(frame,dates):
 if frame.empty:return np.zeros((len(dates),2))
 sums=frame.groupby('tp')[['g','H']].sum().cumsum();pos=sums.index.searchsorted(dates,side='left')
 return np.vstack([np.zeros((1,2)),sums.to_numpy()])[pos]

def update(history,query,n,k):
 a=(history.C*history.M*(history.f_harj-history.L)/history[BASE]).to_numpy()
 g=a*(np.clip(history.rv.to_numpy()/history[BASE].to_numpy(),.125,8.)-1)
 t=pd.DataFrame({'ticker':history.ticker.to_numpy(),'tp':history.tp.to_numpy(),'group':groups(history,n),'g':g,'H':a*a})
 S=groups(query,n);d=np.zeros(len(query));u=np.zeros(len(query))
 for group in np.unique(S):
  indices=np.flatnonzero(S==group);eligible=t.loc[t.group.eq(group)]
  summed=lookup(eligible,query.iloc[indices].date);d[indices]=summed[:,0]/(17+summed[:,1])
  for ticker in query.iloc[indices].ticker.unique():
   ix=indices[query.iloc[indices].ticker.to_numpy()==ticker]
   local=lookup(eligible.loc[eligible.ticker.eq(ticker)],query.iloc[ix].date)
   u[ix]=(local[:,0]+k*d[ix])/(k+local[:,1])
 return S,d,u,np.clip(query.w.to_numpy()+u,0,1)

def forecast(p,W):
 W=np.asarray(W,float)
 return p.C*(p.M*(W*p.f_harj+(1-W)*p.L)+p.D)

def forecasts(period,h,n):
 base=old.frozen(period,h);out={}
 for rule in RULES[n]:
  p=base.copy();p['Sgroup'],p['deltaM'],p['deltaI'],p['Wnew']=update(base,base,n,int(rule[1:]))
  p[f'H{n}_{rule}']=forecast(p,p.Wnew.to_numpy());out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'Sgroup','deltaM','deltaI','Wnew'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
