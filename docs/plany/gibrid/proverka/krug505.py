"""Independent K508 range/turnover retention, thin movement, liquidity withdrawal.
New primary implementation is neither read nor imported. Real reads require root gate.
"""
from pathlib import Path
from functools import lru_cache
import importlib.util,hashlib,json
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base_source=load('krugi411_413');bars=load('krugi111_113')
metrics,core,ROOT,DATA,BASE=base_source.metrics,base_source.core,base_source.ROOT,base_source.DATA,base_source.BASE
RULES={505:('P5','P22','P63')};metrics.old.RULES.update(RULES)
APPROVED=False;MANIFEST=[];NUMERICAL=[]

def gate():assert APPROVED and (ROOT/'krug_505/REZ.csv').is_file() and (ROOT/'deep_505/CHANNELS.csv').is_file(),'Wait root readiness'

def daily(raw,ticker):
 assert not raw.timestamp.duplicated().any();raw=raw.sort_values('timestamp').copy()
 minute=(raw.timestamp-raw.timestamp.dt.normalize()).dt.total_seconds()/60;raw=raw.loc[minute.between(600,1100)].copy()
 assert np.isin((raw.timestamp-raw.timestamp.dt.normalize()).dt.total_seconds()/60,np.arange(600,1101,10)).all()
 prices=raw[['open','high','low','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
 assert raw.high.ge(raw.low).all() and raw.low.le(raw.open).all() and raw.low.le(raw.close).all() and raw.high.ge(raw.open).all() and raw.high.ge(raw.close).all()
 assert np.isfinite(raw.volume).all() and raw.volume.ge(0).all()
 raw['H']=np.log(raw.high/raw.low);raw['r']=np.log(raw.close/raw.open);raw['U']=raw.close*raw.volume;assert np.isfinite(raw[['H','r','U']]).all().all()
 raw['date']=raw.timestamp.dt.normalize();out=[]
 for date,p in raw.groupby('date',sort=True):
  H=p.H.to_numpy();r=p.r.to_numpy();U=p.U.to_numpy();E=np.sum(H**2);T=np.sum(U)
  if len(p)<24 or E<=0 or T<=0:continue
  q=H**2/E;v=U/T;ratio=np.divide(abs(r),H,out=np.zeros(len(H)),where=H>0);ratio=np.minimum(1,ratio)
  x1=np.sum(np.where(H>0,np.minimum(q,v)*(1-ratio),0.));x2=np.sum(np.where(H>0,np.maximum(q-v,0)*ratio,0.))
  adjacent=np.diff(p.timestamp.to_numpy())==np.timedelta64(10,'m');flag=adjacent&(v[1:]<v[:-1])&(q[1:]>q[:-1]);x3=np.sum(np.where(flag,np.minimum(v[:-1],q[1:]),0.))
  out.append(dict(ticker=ticker,date=date,x1=x1,x2=x2,x3=x3))
 return pd.DataFrame(out,columns=['ticker','date','x1','x2','x3'])

def centered(frame):
 out=[]
 for ticker,p in frame.groupby('ticker',sort=False):
  p=p.sort_values('date').copy();x=p[['x1','x2','x3']];p[['x1','x2','x3']]=(x-x.shift().rolling(22,min_periods=22).median()).clip(lower=0).fillna(0.);out.append(p)
 return pd.concat(out,ignore_index=True) if out else frame.copy()

def features(query,history):
 x=np.zeros((len(query),3));dates=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=history.loc[history.ticker.eq(ticker)].sort_values('date');pos=p.date.searchsorted(query.iloc[ix].date,side='left')-1;valid=pos>=0
  if valid.any():
   rows=np.asarray(ix)[valid];x[rows]=p[['x1','x2','x3']].to_numpy()[pos[valid]];dates[rows]=p.date.to_numpy()[pos[valid]]
 assert (dates[~pd.isna(dates)]<query.date.to_numpy()[~pd.isna(dates)]).all()
 return x,dates

def sums(frame,values,dates):
 p=pd.DataFrame(values,columns=['xy','xx']).assign(tp=frame.tp.to_numpy()).groupby('tp').sum().cumsum();pos=p.index.searchsorted(dates,side='left')
 return np.vstack([np.zeros((1,2)),p.to_numpy()])[pos]

def regression(frame,x,j):
 y=frame.rv.to_numpy()/frame[BASE].to_numpy()-1;values=np.column_stack([x[:,j]*y,x[:,j]**2]);all_sums=sums(frame,values,frame.date);g=all_sums[:,0]/(17+all_sums[:,1]);u=np.empty(len(frame))
 for ticker,rows in frame.groupby('ticker',sort=False).indices.items():
  p=frame.iloc[rows];local=sums(p,values[rows],p.date);u[rows]=(local[:,0]+17*g[rows])/(17+local[:,1])
 u=np.clip(u,-.5,0) if j==0 else np.maximum(0,u);beta=np.zeros_like(x);beta[:,j]=u
 return beta

def prediction(frame,x,beta):
 F=frame[BASE].to_numpy()*(1+np.einsum('ij,ij->i',x,beta));assert np.isfinite(F).all() and (F>0).all()
 return F,np.log(F/frame[BASE].to_numpy())

@lru_cache(None)
def history(period):
 gate();out=[];ref=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker']);end=pd.Timestamp(bars.ENDS[period])+pd.Timedelta(days=1)
 for ticker in bars.TICKERS:
  path=bars.DIR/f'{ticker}.parquet';raw=pd.read_parquet(path,columns=['timestamp','open','high','low','close','volume'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert raw.timestamp.ge('2014-01-01').all() and raw.timestamp.lt(end).all();old=bars.clean(raw,ticker);sha=hashlib.sha256(pd.util.hash_pandas_object(old,index=False).to_numpy().tobytes()).hexdigest();r=ref.loc[(period,ticker)];assert sha==r.sha256_normalized and len(raw)==r.raw_rows and len(old)==r.selected_rows
  frame=daily(raw,ticker);out.append(frame);MANIFEST.append(dict(period=period,ticker=ticker,rows=len(raw),selected_rows=len(old),days=len(frame),sha256_BAR111=sha,sha256_daily=hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()))
 print('505 source17 and private daily input PASS',period,flush=True)
 return centered(pd.concat(out,ignore_index=True))

@lru_cache(None)
def forecasts(period,h,n=505):
 gate();assert n==505;base=base_source.stream(period,h);x,source_date=features(base,history(period));out={}
 for rule,j in zip(RULES[505],range(3)):
  beta=regression(base,x,j);F,B=prediction(base,x,beta);p=base.copy();p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=source_date;name=f'H505_{rule}';p[name]=F
  saved=pd.read_parquet(DATA/f'krug_505/{name}_{period}_h{h}.parquet')
  if 'source_date' in saved:pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(period=period,h=h,rule=rule,rows=len(p),max_x=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_b=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_F=float(abs(F-saved[name]).max())))
  out[rule]=p
 return out

def channels():
 # Published CHANNELS convention: P22, including its zero coefficients.
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h)['P22']
  for j in (1,2,3):
   rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/'deep_505/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print('505 published P22 CHANNELS PASS; all3 rules separately checked in forecasts',flush=True)

def audit():
 gate();metrics.audit(505,predict=forecasts,rules=RULES[505],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[505]=RULES[505];core.binding.retained_baseline(505);metrics.old.rmse_comparison(505)
 for rule in RULES[505]:metrics.old.benchmark_tables(505,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUT_505_INDEPENDENT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_505_INDEPENDENT.csv',index=False)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--root-approved',action='store_true');args=q.parse_args();APPROVED=args.root_approved;audit()
