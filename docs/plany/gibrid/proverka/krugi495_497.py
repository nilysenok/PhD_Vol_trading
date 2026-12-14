"""Independent K498–500 wick asymmetry, persistence and next-bar breakout."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
previous=load('krugi396_398');source=load('krugi411_413')
metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (495,496,497)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS and parent signal'

def prepare(raw,ticker):
 assert not raw.timestamp.duplicated().any();minute=(raw.timestamp-raw.timestamp.dt.normalize()).dt.total_seconds()/60;p=raw.loc[minute.between(600,1100)].copy()
 assert np.isin((p.timestamp-p.timestamp.dt.normalize()).dt.total_seconds()/60,np.arange(600,1101,10)).all()
 prices=p[['open','high','low','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
 assert p.low.le(p.open).all() and p.low.le(p.close).all() and p.high.ge(p.open).all() and p.high.ge(p.close).all()
 p['ticker']=ticker;return p[['ticker','timestamp','open','high','low','close']]

def channels_day(O,H,L,C,n):
 O,H,L,C=[np.ascontiguousarray(v,dtype=float) for v in (O,H,L,C)];assert O.shape==H.shape==L.shape==C.shape and O.ndim==2 and O.shape[1]==51 and n in RULES
 U=np.log(H/np.maximum(O,C));D=np.log(np.minimum(O,C)/L);V=np.sum(np.log(H/L)**2,axis=1)
 if n==495:values=np.column_stack([np.sum(U*U,axis=1),np.sum(D*D,axis=1),np.sum(2*U*D,axis=1)])
 elif n==496:values=np.column_stack([np.sum(U[:,:-1]*U[:,1:],axis=1),np.sum(D[:,:-1]*D[:,1:],axis=1),np.sum(U[:,:-1]*D[:,1:]+D[:,:-1]*U[:,1:],axis=1)])
 else:
  a=np.minimum(U[:,:-1],np.maximum(0.,np.log(C[:,1:]/H[:,:-1])));b=np.minimum(D[:,:-1],np.maximum(0.,np.log(L[:,:-1]/C[:,1:])))
  values=np.column_stack([np.sum(a*a,axis=1),np.sum(b*b,axis=1),np.sum((U[:,:-1]-a)**2+(D[:,:-1]-b)**2,axis=1)])
 return np.divide(values,V[:,None],out=np.zeros_like(values),where=V[:,None]>0)

def daily(frame,n):
 assert not frame.duplicated(['ticker','timestamp']).any();rows=[]
 for ticker,p in frame.groupby('ticker',sort=False):
  p=p.copy();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;grids=[p.pivot(index='date',columns='minute',values=col).reindex(columns=np.arange(600,1101,10)).sort_index() for col in ('open','high','low','close')]
  good=np.logical_and.reduce([np.isfinite(g.to_numpy()).all(axis=1) for g in grids]);grids=[g.loc[good] for g in grids];x=channels_day(*(g.to_numpy() for g in grids),n)
  block=pd.DataFrame(x,columns=['x1','x2','x3']);block['date']=grids[0].index.to_numpy();block['ticker']=ticker;rows.append(block)
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['ticker','date','x1','x2','x3'])

@lru_cache(None)
def raw(period):
 end=pd.Timestamp(previous.old.bars.ENDS[period])+pd.Timedelta(days=1);prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker']);blocks=[]
 for ticker in previous.old.bars.TICKERS:
  p=pd.read_parquet(previous.old.bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert p.timestamp.ge('2014-01-01').all() and p.timestamp.lt(end).all();clean=previous.old.bars.clean(p,ticker);sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest();ref=prior.loc[(period,ticker)];assert sha==ref.sha256_normalized and len(p)==ref.raw_rows and len(clean)==ref.selected_rows
  prices=prepare(p,ticker);MANIFEST.append(dict(period=period,ticker=ticker,raw_rows=len(p),selected_rows=len(prices),last=str(prices.timestamp.max()),sha256_111=sha,sha256_ohlc=hashlib.sha256(pd.util.hash_pandas_object(prices,index=False).to_numpy().tobytes()).hexdigest()));blocks.append(prices)
 print('PASS 17 normalized source hashes, OHLC bounds and cutoff',period,flush=True);return pd.concat(blocks,ignore_index=True)

@lru_cache(None)
def history(period,n):
 require_gate(n);return previous.centered(daily(raw(period),n))

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,date=source.old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/WICK_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
