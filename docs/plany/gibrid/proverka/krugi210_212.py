"""Independent K213–215 continuous/jump multiscale states and causal ridge."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

core=load('krugi171_173');apply=load('krugi186_188')
metrics=core.a;ROOT,DATA=metrics.ROOT,metrics.DATA
RULES={n:('P5','P22','P63') for n in (210,211,212)}
metrics.old.RULES.update(RULES)

def components(raw):
 p=raw[['ticker','date','rv','jump']].sort_values(['ticker','date']).reset_index(drop=True).copy()
 p=p.loc[np.isfinite(p.rv)&p.rv.gt(0)].copy()
 jump=p.jump.fillna(0.).clip(lower=0.).to_numpy();rv=p.rv.to_numpy()
 jump=np.minimum(jump,rv);p['c']=np.maximum(rv-jump,rv/20);p['j']=rv-p.c
 market=p.groupby('date').c
 p['m']=market.transform('median').where(market.transform('count').ge(12))
 return p.loc[np.isfinite(p.m)&p.m.gt(0)].reset_index(drop=True)

def features(history,query,n):
 out=np.zeros((len(query),3))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  g=history.loc[history.ticker.eq(ticker)].sort_values('date')
  if g.empty:continue
  c=g.c;j=g.j;m=g.m;r=c/m
  def E(s,k):return s.ewm(span=k,adjust=False).mean().to_numpy()
  if n==210:x=np.column_stack([np.log(E(c,5)/E(c,63)),np.log(E(m,5)/E(m,63)),np.log(E(r,5)/E(r,63))])
  elif n==211:x=np.column_stack([np.log1p(E(j,k)/E(c,63)) for k in (5,22,63)])
  else:x=np.column_stack([np.log(E(r,k)/E(r,252)) for k in (5,22,63)])
  pos=g.date.searchsorted(query.iloc[ix].date,side='left')
  out[ix]=np.vstack([np.zeros((1,3)),np.clip(x,-2,2)])[pos]
 return out

@lru_cache(None)
def history(period):return components(core.states.source(core.ENDS[period]))

@lru_cache(None)
def design(period,h,n):return features(history(period),metrics.prior(period,h)['P22'],n)

def forecasts(period,h,n):
 base=metrics.prior(period,h)['P22'];x=design(period,h,n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  p[f'H{n}_{rule}']=apply.forecast(p,B);out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=('H152_P22','x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
