"""Independent K315–317 session residual structure; audit each round on notice."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked309',Path(__file__).with_name('krugi309_311.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (312,313,314)}
metrics.old.RULES.update(RULES);MANIFEST=[]

def daily(frame,n,universe=old.bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any()
 table=frame.pivot(index='timestamp',columns='ticker',values='r').reindex(columns=list(universe)).sort_index();rows=[]
 for ticker in universe:
  paired=old.pair_series(table,ticker,0)
  for date,g in paired.groupby(paired.timestamp.dt.normalize(),sort=True):
   if len(g)<24:continue
   e=g.r.to_numpy()-g.m.to_numpy();square=e*e;total=np.sum(square)
   if total<=0:continue
   if n==312:value=abs(np.sum(e))/np.sum(abs(e))
   elif n==313:value=np.max(square)/total
   elif n==314:
    minute=(g.timestamp-g.timestamp.dt.normalize()).dt.total_seconds().to_numpy()/60
    value=np.sum(((minute-600)/500)*square)/total
   else:raise ValueError(n)
   rows.append(dict(ticker=ticker,date=date,value=value))
 return pd.DataFrame(rows,columns=['ticker','date','value'])

def centered(data):
 parts=[]
 for ticker,p in data.groupby('ticker',sort=False):
  p=p.sort_values('date').copy();p['value']=p.value-p.value.shift(1).rolling(22,min_periods=22).mean()
  parts.append(p.loc[p.value.notna()])
 return pd.concat(parts,ignore_index=True) if parts else data.copy()

@lru_cache(None)
def history(period,n):
 blocks=[];end=pd.Timestamp(old.bars.ENDS[period])+pd.Timedelta(days=1)
 prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker'])
 for ticker in old.bars.TICKERS:
  raw=pd.read_parquet(old.bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert raw.timestamp.ge('2014-01-01').all() and raw.timestamp.lt(end).all()
  clean=old.bars.clean(raw,ticker);sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest()
  expected=prior.loc[(period,ticker)]
  assert sha==expected.sha256_normalized and len(raw)==expected.raw_rows and len(clean)==expected.selected_rows
  MANIFEST.append(dict(n=n,period=period,ticker=ticker,raw_rows=len(raw),selected_rows=len(clean),sha256_normalized=sha))
  blocks.append(clean[['ticker','timestamp','r']])
 print('PASS 17 normalized source hashes and cutoffs',n,period,flush=True)
 return centered(daily(pd.concat(blocks,ignore_index=True),n))

def forecasts(period,h,n):
 base=old.old.frozen(period,h);x=old.features(history(period,n),base);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  p[f'H{n}_{rule}']=old.old.old.old.forecast(p,B);out[rule]=p
 return out

def mean_abs_channels(p):
 x=p[['x1','x2','x3']].to_numpy();b=p[['b1','b2','b3']].to_numpy()
 return np.mean(np.abs(x*b),axis=0)

def channels(n):
 p=forecasts('T2019',22,n)['P22'];value=mean_abs_channels(p)
 saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index('window').sort_index()
 assert len(saved)==3 and saved.index.tolist()==[1,5,22]
 np.testing.assert_allclose(value,saved.mean_abs.to_numpy(),rtol=1e-12,atol=1e-14)
 print('PASS P22/T2019/h22 mean(abs(x*b)) before clip; rows',len(p),'channels',dict(zip((1,5,22),map(float,value))),flush=True)
 return value

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or [312]:
  audit(n,not args.no_benchmarks)
  pd.DataFrame([r for r in MANIFEST if r['n']==n]).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False)
