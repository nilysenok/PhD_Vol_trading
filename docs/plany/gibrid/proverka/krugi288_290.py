"""Independent K291–293 fixed-universe peer meeting-news indicators."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi276_278');news=load('krugi279_281')
stream,metrics,core,ROOT,DATA,BASE=old.stream,old.metrics,old.core,old.ROOT,old.DATA,old.BASE
UNIVERSE=core.binding.UNIVERSE
RULES={n:('P5','P22','P63') for n in (288,289,290)}
metrics.old.RULES.update(RULES)

def features(rows,records,n,universe=UNIVERSE):
 if n in (288,289):events=news.news_events(records,279 if n==288 else 280)
 elif n==290:events=pd.concat([news.news_events(records,i) for i in (279,280,281)],ignore_index=True)
 else:raise ValueError(n)
 dates=pd.DatetimeIndex(sorted(rows.date.unique()));indicator=np.zeros((len(dates),len(universe),3))
 for paper,ticker in enumerate(universe):
  observed=np.sort(events.loc[events.ticker.eq(ticker),'known'].to_numpy(dtype='datetime64[ns]'))
  for j,(lo,hi) in enumerate(((0,2),(3,7),(8,21))):
   left=dates.to_numpy()-np.timedelta64(hi,'D');right=dates.to_numpy()-np.timedelta64(lo,'D')
   count=np.searchsorted(observed,right,side='right')-np.searchsorted(observed,left,side='left')
   indicator[:,paper,j]=(count>0)
 peer=(indicator.sum(axis=1)[:,None,:]-indicator)/(len(universe)-1)
 if n==288:value=indicator*(1-peer)
 elif n==289:value=indicator*peer
 else:value=peer
 position=dates.get_indexer(rows.date);own=np.array([universe.index(t) for t in rows.ticker])
 return value[position,own,:]

@lru_cache(None)
def records():
 old.active();news.APPROVED=True
 return news.records()

def forecasts(period,h,n):
 old.active();base=stream.old.frozen(period,h);x=features(base,records(),n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  adjusted=stream.old.old.old.forecast(p,B).to_numpy()
  p[f'H{n}_{rule}']=np.where(np.all(x==0,axis=1),base[BASE].to_numpy(),adjusted);out[rule]=p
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
 p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--active-approved',action='store_true');args=p.parse_args()
 old.APPROVED=args.active_approved;old.active();stream.inventory();records()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
