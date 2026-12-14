"""Independent K270–272 matured calendar-delay frequencies and shifted DVCA."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked255',Path(__file__).with_name('krugi255_257.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (267,268,269)}
metrics.old.RULES.update(RULES)

def calendar_errors(history,h):
 estimated=old.dvca.target(history.date,h,False).to_numpy()
 actual=history.tp.to_numpy();assert not pd.isna(actual).any() and not pd.isna(estimated).any()
 return (actual-estimated)/np.timedelta64(1,'D')

def weights(history,query,h,k):
 error=calendar_errors(history,h);left=np.zeros(len(query));right=np.zeros(len(query))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  rows=np.flatnonzero(history.ticker.to_numpy()==ticker);rows=rows[np.argsort(history.tp.to_numpy()[rows],kind='stable')]
  if not len(rows):continue
  dates=history.tp.to_numpy()[rows];pos=np.searchsorted(dates,query.iloc[ix].date.to_numpy(),side='left')
  counts=np.minimum(np.arange(1,len(rows)+1),63)
  lower=pd.Series((error[rows]<0).astype(float)).rolling(63,min_periods=1).sum().to_numpy()
  upper=pd.Series((error[rows]>0).astype(float)).rolling(63,min_periods=1).sum().to_numpy()
  denominator=np.r_[k,counts+k][pos]
  left[ix]=np.r_[0.,lower][pos]/denominator;right[ix]=np.r_[0.,upper][pos]/denominator
 return left,right

@lru_cache(None)
def shifted(period,h):
 base=old.old.frozen(period,h);_,prices=metrics.inputs();versions=old.dvca.events(period);result=[]
 for step in (-1,1):
  j=old.bank(base,h+step,versions,prices)
  result.append(.75*(j[:,0]+j[:,1]+j.mean(axis=1))/3)
 source=pd.read_parquet(DATA/f'krug_261/H261_P5_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','Dminus','Dplus'])
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
 for value,col in zip(result,('Dminus','Dplus')):np.testing.assert_allclose(value,source[col],rtol=1e-12,atol=1e-14)
 print('PASS independently reconstructed same-origin Dminus/Dplus',period,h,flush=True)
 return tuple(result)

def dividend(D,minus,plus,left,right,n):
 if n==267:return (1-left)*D+left*minus
 if n==268:return (1-right)*D+right*plus
 if n==269:return (1-left-right)*D+left*minus+right*plus
 raise ValueError(n)

def apply(base,D):
 result=base[BASE].to_numpy().copy();changed=D!=base.D.to_numpy()
 value=base.C*(base.M*(base.w*base.f_harj+(1-base.w)*base.L)+D)
 result[changed]=value.to_numpy()[changed];return result

def forecasts(period,h,n):
 base=old.old.frozen(period,h);minus,plus=shifted(period,h);out={}
 for rule in RULES[n]:
  p=base.copy();l,r=weights(base,base,h,int(rule[1:]));p['leftW']=l;p['rightW']=r
  p['Dnew']=dividend(base.D.to_numpy(),minus,plus,l,r,n)
  p[f'H{n}_{rule}']=apply(base,p.Dnew.to_numpy());out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'leftW','rightW','Dnew'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args();old.inventory()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
