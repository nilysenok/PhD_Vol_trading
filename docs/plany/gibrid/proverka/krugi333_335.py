"""Independent K336–338 power-weighted continuous scale memory."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked318',Path(__file__).with_name('krugi318_320.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (333,334,335)}
UNIVERSE,ENDS=old.UNIVERSE,old.ENDS;metrics.old.RULES.update(RULES)
NUMERICAL=[]

def transform(raw,n,universe=UNIVERSE):
 p=raw.loc[raw.date.ge('2014-01-01')].copy()
 assert p.ticker.isin(universe).all() and not p.duplicated(['ticker','date']).any()
 rv=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=list(universe)).sort_index()
 jump=p.pivot(index='date',columns='ticker',values='jump').reindex(index=rv.index,columns=list(universe))
 valid=np.isfinite(rv).all(axis=1)&rv.gt(0).all(axis=1)&np.isfinite(jump).all(axis=1)&jump.ge(0).all(axis=1)&jump.le(rv).all(axis=1)
 rv=rv.loc[valid];jump=jump.loc[valid]
 V=rv.rolling(22,min_periods=22).median().shift(1)
 if n==333:y=np.log1p((rv-jump)/V)
 elif n==334:y=np.log1p(jump/V)
 elif n==335:
  y=np.log(rv/V);y=y.sub(y.median(axis=1),axis=0)
 else:raise ValueError(n)
 y=y.loc[np.isfinite(y.to_numpy()).all(axis=1)]
 result=y-y.rolling(252,min_periods=252).median().shift(1)
 return result.loc[np.isfinite(result.to_numpy()).all(axis=1)]

def features(query,table,h):
 pos=table.index.searchsorted(query.date,side='left');own=table.columns.get_indexer(query.ticker)
 assert (own>=0).all()
 x=np.zeros((len(query),3));dates=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 valid=pos>0;dates[valid]=table.index.to_numpy()[pos[valid]-1];values=table.to_numpy()
 for count in np.unique(pos):
  rows=np.flatnonzero(pos==count)
  for j,(left,right) in enumerate(((1,5),(6,22),(23,252))):
   if count<right:continue
   sample=values[count-right:count-left+1][::-1]
   weight=(np.arange(left,right+1,dtype=float)+h)**(-.5)
   mean=np.sum(sample*weight[:,None],axis=0)/np.sum(weight)
   x[rows,j]=mean[own[rows]]
 x=np.clip(x,-2,2)
 assert (dates[valid]<query.date.to_numpy()[valid]).all()
 return x,dates

@lru_cache(None)
def history(period,n):
 raw=old.old.label_source(ENDS[period]);assert raw.date.le(ENDS[period]).all()
 return transform(raw,n)

@lru_cache(None)
def forecasts(period,h,n):
 base=old.frozen(period,h);x,date=features(base,history(period,n),h);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  stored=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(p.source_date,stored.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],stored[col],rtol=1e-12,atol=1e-14,err_msg=col)
  for j in range(3):
   sx=stored[f'x{j+1}'].to_numpy();sb=stored[f'b{j+1}'].to_numpy()
   NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,channel=f'x{j+1}',mean_abs_x=float(abs(x[:,j]).mean()),mean_abs_x_frozen=float(abs(sx).mean()),max_dx=float(abs(x[:,j]-sx).max()),max_db=float(abs(beta[:,j]-sb).max()),mean_abs_xb=float(abs(x[:,j]*beta[:,j]).mean()),mean_abs_xb_frozen=float(abs(sx*sb).mean()),zero_pattern_diff=int(((x[:,j]==0)!=(sx==0)).sum()),opposite_sign=int(((x[:,j]*sx)<0).sum()),max_forecast_diff=float(abs(p[name]-stored[name]).max()),rows=len(p)))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS all horizons: mean|x|, mean|x*b| before clip PASS',flush=True)
 print(own.to_string(),flush=True)

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/POWER_MEMORY_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES);p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or [333]:audit(n,not args.no_benchmarks)
