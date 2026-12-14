"""Independent K261–263 mature losses of four PIT dividend calendars."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked255',Path(__file__).with_name('krugi255_257.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (258,259,260)}
PRIOR=np.array([5.,5.,1.,1.])/12
metrics.old.RULES.update(RULES)

def loss_history(base,j):
 different=np.ptp(j,axis=1)>0
 risk=(base.M*(base.w*base.f_harj+(1-base.w)*base.L)).to_numpy()
 f=base.C.to_numpy()[:,None]*(risk[:,None]+.75*j)
 ratio=base.rv.to_numpy()[:,None]/f;loss=ratio-1-np.log(ratio)
 error=np.tanh(loss-loss.mean(axis=1,keepdims=True))
 t=base[['ticker','tp']].copy()
 t[['v0','v1','v2','v3']]=error;t['count']=1.
 return t.loc[different].reset_index(drop=True)

def lookup(frame,dates):
 if frame.empty:return np.zeros((len(dates),5))
 sums=frame.groupby('tp')[['v0','v1','v2','v3','count']].sum().cumsum()
 pos=sums.index.searchsorted(dates,side='left')
 return np.vstack([np.zeros((1,5)),sums.to_numpy()])[pos]

def update(history,j,query,n,k):
 t=loss_history(history,j);global_values=lookup(t,query.date)
 weights=np.zeros((len(query),4))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  local=lookup(t.loc[t.ticker.eq(ticker)],query.iloc[ix].date)
  s=local[:,:4];number=local[:,4,None]
  S=global_values[ix,:4];N=global_values[ix,4,None]
  if n==258:v=s/(number+k)
  elif n==259:v=(s+k*S/(N+17))/(number+k)
  elif n==260:v=(s+k*(S-s)/(N-number+17))/(number+k)
  else:raise ValueError(n)
  unnormalized=PRIOR*np.exp(-v)
  weights[ix]=unnormalized/unnormalized.sum(axis=1,keepdims=True)
 return weights

def apply(base,j,weights):
 active=np.ptp(j,axis=1)>0;D=base.D.to_numpy().copy()
 D[active]=.75*np.sum(weights[active]*j[active],axis=1)
 F=base[BASE].to_numpy().copy()
 value=base.C*(base.M*(base.w*base.f_harj+(1-base.w)*base.L)+D)
 F[active]=value.to_numpy()[active]
 return D,F

def forecasts(period,h,n):
 base=old.old.frozen(period,h);j=old.additions(period,h);out={}
 for rule in RULES[n]:
  p=base.copy();W=update(base,j,base,n,int(rule[1:]))
  p[['cal0','cal1','cal2','cal3']]=W;p['Dnew'],p[f'H{n}_{rule}']=apply(base,j,W);out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'cal0','cal1','cal2','cal3','Dnew'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 old.inventory()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
