"""Independent K360–362 independent centered direction and synchrony of bar shares."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi318_320');bars=load('krugi111_113')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (357,358,359)}
metrics.old.RULES.update(RULES);APPROVED=False;MANIFEST=[];NUMERICAL=[]

def require_gate():assert APPROVED,'Real audit waits for parent signal and --run-admitted'

def cosines(frame):
 p=frame[['timestamp','r','turnover']].copy();assert not p.timestamp.duplicated().any()
 p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60
 grid=np.arange(600,1101,10)
 r=p.pivot(index='date',columns='minute',values='r').reindex(columns=grid).sort_index()
 v=p.pivot(index='date',columns='minute',values='turnover').reindex(index=r.index,columns=grid)
 count=p.groupby('date').size().reindex(r.index)
 good=count.eq(51)&np.isfinite(r.to_numpy()).all(axis=1)&np.isfinite(v.to_numpy()).all(axis=1)&v.ge(0).all(axis=1)
 r=r.loc[good];v=v.loc[good];s=r.pow(2).sum(axis=1);t=v.sum(axis=1);positive=s.gt(0)&t.gt(0)
 square=r.loc[positive].pow(2).div(s.loc[positive],axis=0);volume=v.loc[positive].div(t.loc[positive],axis=0)
 P=(square-square.shift().rolling(63,min_periods=63).mean()).to_numpy()
 V=(volume-volume.shift().rolling(63,min_periods=63).mean()).to_numpy()
 def cosine(a,b):
  norm=np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1));out=np.full(len(a),np.nan)
  np.divide(np.sum(a*b,axis=1),norm,out=out,where=norm>0);return out
 out=pd.DataFrame({'A':cosine(P,V),'B':cosine(P[:,1:],V[:,:-1]),'C':cosine(P[:,:-1],V[:,1:])},index=square.index)
 return out.loc[np.isfinite(out.to_numpy()).all(axis=1)]

def daily(frame,n):
 q=cosines(frame)
 if n==357:return (q.B-q.C)/2
 if n==358:return (q.B+q.C)/2
 if n==359:return q.A-(q.B+q.C)/2
 raise ValueError(n)

def deviations(indicators):
 rows=[]
 for ticker,series in indicators.items():
  series=series.sort_index();value=series-series.shift().rolling(63,min_periods=63).mean()
  good=value.dropna();rows.append(pd.DataFrame({'ticker':ticker,'date':good.index,'deviation':good.to_numpy()}))
 p=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['ticker','date','deviation'])
 if p.empty:return p.assign(common=pd.Series(dtype=float),idio=pd.Series(dtype=float),product=pd.Series(dtype=float))
 grouped=p.groupby('date').deviation
 p['common']=grouped.transform('median').where(grouped.transform('count').ge(12))
 p=p.loc[p.common.notna()].copy();p['idio']=p.deviation-p.common;p['product']=p.common*p.idio
 return p.sort_values(['ticker','date']).reset_index(drop=True)

def features(query,data,h):
 x=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=data.loc[data.ticker.eq(ticker)].sort_values('date')
  if p.empty:continue
  mean=p[['common','idio','product']].rolling(h,min_periods=h).mean().fillna(0.).to_numpy()
  pos=p.date.searchsorted(query.iloc[ix].date,side='left')
  x[ix]=np.vstack([np.zeros((1,3)),mean])[pos]
  valid=pos>0;rows=np.asarray(ix)[valid]
  observed[rows]=p.date.to_numpy()[pos[valid]-1]
 valid=~pd.isna(observed)
 age=np.zeros(len(query));age[valid]=(query.date.to_numpy()[valid]-observed[valid])/np.timedelta64(1,'D')
 x[age>7]=0.
 assert (observed[valid]<query.date.to_numpy()[valid]).all()
 return x,observed

@lru_cache(None)
def history(period,n):
 require_gate();out={};end=pd.Timestamp(bars.ENDS[period])+pd.Timedelta(days=1)
 prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker'])
 for ticker in bars.TICKERS:
  raw=pd.read_parquet(bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','high','low','close','volume'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert raw.timestamp.ge('2014-01-01').all() and raw.timestamp.lt(end).all()
  clean=bars.clean(raw,ticker);sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest()
  reference=prior.loc[(period,ticker)]
  assert sha==reference.sha256_normalized and len(raw)==reference.raw_rows and len(clean)==reference.selected_rows
  clean=clean.merge(raw[['timestamp','close','volume']],on='timestamp',how='left',validate='one_to_one')
  clean['turnover']=clean.close*clean.volume
  out[ticker]=daily(clean,n)
  MANIFEST.append(dict(round=n,period=period,ticker=ticker,raw_rows=len(raw),selected_rows=len(clean),joint_cosine_days=len(out[ticker]),sha256_normalized=sha,sha256_turnover=hashlib.sha256(pd.util.hash_pandas_object(clean[['timestamp','turnover']],index=False).to_numpy().tobytes()).hexdigest()))
 print('PASS 17 source hashes, cutoff and complete-grid measures',n,period,flush=True)
 return deviations(out)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate();base=old.frozen(period,h);x,date=features(base,history(period,n),h);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for j in (1,2,3):
   sx=saved[f'x{j}'].to_numpy();sb=saved[f'b{j}'].to_numpy()
   NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,channel=f'x{j}',max_dx=float(abs(x[:,j-1]-sx).max()),max_db=float(abs(beta[:,j-1]-sb).max()),mean_abs_x=float(abs(x[:,j-1]).mean()),mean_abs_xb=float(abs(x[:,j-1]*beta[:,j-1]).mean()),zero_pattern_diff=int(((x[:,j-1]==0)!=(sx==0)).sum()),opposite_sign=int(((x[:,j-1]*sx)<0).sum())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS all horizons: mean|x| and mean|x*b| before clip PASS',flush=True)
 print(own.to_string(),flush=True)

def audit(n,benchmarks=True):
 require_gate();metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n)
 pd.DataFrame([r for r in MANIFEST if r['round']==n]).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False)
 pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/COSINE_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES);p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--run-admitted',action='store_true');args=p.parse_args()
 APPROVED=args.run_admitted
 for n in args.n or [357]:audit(n,not args.no_benchmarks)
