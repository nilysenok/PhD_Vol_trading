"""Independent K219–221 sign persistence of mature frozen forecast triples."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked198',Path(__file__).with_name('krugi198_200.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (216,217,218)}
metrics.old.RULES.update(RULES)

@lru_cache(None)
def frozen(period,h):
 p=metrics.prior(period,h)['P22'].copy()
 stored=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet',columns=['ticker','date','tp','rv',BASE])
 pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],stored[['ticker','date','tp','rv']],check_exact=True)
 np.testing.assert_allclose(p[BASE],stored[BASE],rtol=1e-12,atol=1e-14)
 # Signs near zero are defined by the already frozen forecasts, without epsilon.
 p[BASE]=stored[BASE].to_numpy()
 return p

@lru_cache(None)
def history(period):return old.triples({h:frozen(period,h) for h in (1,5,22)})

def features(history,query,n):
 result=np.zeros((len(query),3))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  g=history.loc[history.ticker.eq(ticker)].sort_values('tp')
  if g.empty:continue
  x=g[['a','b','e']].reset_index(drop=True)
  if n in (216,217):
   product=x*x.shift();mask=product.gt(0) if n==216 else product.lt(0)
   values=x.where(mask,0.).rolling(22,min_periods=1).mean().to_numpy()
  elif n==218:
   values=np.sign(x).rolling(22,min_periods=1).mean().to_numpy()*x.abs().rolling(22,min_periods=1).median().to_numpy()
  else:raise ValueError(n)
  pos=g.tp.searchsorted(query.iloc[ix].date,side='left')
  result[ix]=np.vstack([np.zeros((1,3)),values])[pos]
 return result

def forecasts(period,h,n):
 base=frozen(period,h);x=features(history(period),base,n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  p[f'H{n}_{rule}']=old.old.forecast(p,B);out[rule]=p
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
