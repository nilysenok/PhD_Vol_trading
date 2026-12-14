"""Independent K312–314 same-day lead/lag correlations of 10-minute returns."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi216_218');bars=load('krugi111_113')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (309,310,311)}
OFFSETS={309:-10,310:0,311:10};MANIFEST=[]
metrics.old.RULES.update(RULES)

def pair_series(table,ticker,offset):
 own=table[ticker].dropna();count=table.notna().sum(axis=1)-table[ticker].notna().astype(int)
 total=table.sum(axis=1)-table[ticker].fillna(0.)
 market=(total/count).where(count>=12)
 requested=own.index+pd.Timedelta(minutes=offset)
 value=market.reindex(requested).to_numpy()
 valid=np.isfinite(value)&(own.index.normalize().to_numpy()==requested.normalize().to_numpy())
 return pd.DataFrame({'timestamp':own.index[valid],'r':own.to_numpy()[valid],'m':value[valid]})

def daily_correlations(frame,offset,universe=bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any()
 table=frame.pivot(index='timestamp',columns='ticker',values='r').reindex(columns=list(universe)).sort_index()
 rows=[]
 for ticker in universe:
  paired=pair_series(table,ticker,offset)
  for date,g in paired.groupby(paired.timestamp.dt.normalize(),sort=True):
   if len(g)<24:continue
   r=g.r.to_numpy();m=g.m.to_numpy();den=np.sqrt(np.sum(r*r)*np.sum(m*m))
   if den<=0:continue
   rows.append(dict(ticker=ticker,date=date,value=np.sum(r*m)/den,pairs=len(g)))
 return pd.DataFrame(rows,columns=['ticker','date','value','pairs'])

@lru_cache(None)
def history(period):
 blocks=[];end=pd.Timestamp(bars.ENDS[period])+pd.Timedelta(days=1)
 prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker'])
 for ticker in bars.TICKERS:
  path=bars.DIR/f'{ticker}.parquet'
  raw=pd.read_parquet(path,columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert raw.timestamp.ge('2014-01-01').all() and raw.timestamp.lt(end).all()
  clean=bars.clean(raw,ticker)
  sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest()
  row=prior.loc[(period,ticker)]
  assert sha==row.sha256_normalized and len(raw)==row.raw_rows and len(clean)==row.selected_rows
  MANIFEST.append(dict(period=period,ticker=ticker,raw_rows=len(raw),selected_rows=len(clean),last=str(clean.timestamp.max()),sha256_normalized=sha))
  blocks.append(clean[['ticker','timestamp','r']])
 frame=pd.concat(blocks,ignore_index=True)
 print('PASS 17 normalized bar sources equal independent111 manifest',period,flush=True)
 return {n:daily_correlations(frame,offset) for n,offset in OFFSETS.items()}

def features(history,query):
 x=np.zeros((len(query),3))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=history.loc[history.ticker.eq(ticker)].sort_values('date')
  if p.empty:continue
  mean=np.column_stack([p.value.rolling(k,min_periods=k).mean().fillna(0.).to_numpy() for k in (1,5,22)])
  pos=p.date.searchsorted(query.iloc[ix].date,side='left')
  x[ix]=np.vstack([np.zeros((1,3)),mean])[pos]
 return x

def forecasts(period,h,n):
 base=old.frozen(period,h);x=features(history(period)[n],base);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  p[f'H{n}_{rule}']=old.old.old.forecast(p,B);out[rule]=p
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
 pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/BAR309_INPUT_AUDIT.csv',index=False)
