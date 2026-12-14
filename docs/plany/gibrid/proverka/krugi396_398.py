"""Independent K399–401 amplitude-free inactivity/return/permutation indicators."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi375_377');slopes=load('krugi165_167')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (396,397,398)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


def indicators(raw,ticker):
 assert not raw.timestamp.duplicated().any()
 minute=(raw.timestamp-raw.timestamp.dt.normalize()).dt.total_seconds()/60
 p=raw.loc[minute.between(600,1100)].copy()
 prices=p[['open','high','low','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
 assert p.low.le(p.open).all() and p.low.le(p.close).all() and p.high.ge(p.open).all() and p.high.ge(p.close).all()
 minutes=(p.timestamp-p.timestamp.dt.normalize()).dt.total_seconds()/60;assert np.isin(minutes,np.arange(600,1101,10)).all()
 p['F']=p.high.eq(p.low).astype(float);p['Z']=p.close.eq(p.open).astype(float);p['R']=p.Z-p.F;assert p.R.between(0,1).all()
 return p[['timestamp','F','R','Z']].assign(ticker=ticker)


def permutation_excess(v):
 v=np.asarray(v,float);assert v.ndim==2 and v.shape[1]==51 and np.isin(v,[0.,1.]).all()
 k=v.sum(axis=1);return np.mean(v[:,:-1]*v[:,1:],axis=1)-k*(k-1)/(51*50)


def daily(frame,n,universe=old.bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any();tables={name:frame.pivot(index='timestamp',columns='ticker',values=name).reindex(columns=list(universe)).sort_index() for name in ('F','R','Z')};blocks=[]
 for ticker in universe:
  grids=[]
  for name in ('F','R','Z'):
   table=tables[name];v=table[ticker]
   if n==398:
    others=table.notna().sum(axis=1)-v.notna().astype(int);mean=((table.sum(axis=1)-v.fillna(0.))/others).where(others.ge(12));v=v-mean
   temp=pd.DataFrame({'timestamp':v.index,'v':v.to_numpy()});temp['date']=temp.timestamp.dt.normalize();temp['minute']=(temp.timestamp-temp.date).dt.total_seconds()/60
   grid=temp.pivot(index='date',columns='minute',values='v').reindex(columns=np.arange(600,1101,10)).sort_index();grids.append(grid)
  good=np.logical_and.reduce([np.isfinite(g.to_numpy()).all(axis=1) for g in grids]);grids=[g.loc[good] for g in grids]
  if n==396:q=np.column_stack([grids[0].mean(axis=1),grids[1].mean(axis=1),grids[2].iloc[:,-17:].mean(axis=1)-grids[2].iloc[:,:17].mean(axis=1)])
  elif n==397:q=np.column_stack([permutation_excess(g.to_numpy()) for g in grids])
  else:assert n==398;q=np.column_stack([g.mean(axis=1) for g in grids])
  block=pd.DataFrame(q,columns=['x1','x2','x3']);block['date']=grids[0].index.to_numpy();block['ticker']=ticker;blocks.append(block)
 return pd.concat(blocks,ignore_index=True)


def centered(frame):
 parts=[]
 for ticker,p in frame.groupby('ticker',sort=False):
  p=p.sort_values('date').copy();values=p[['x1','x2','x3']];p[['x1','x2','x3']]=values-values.shift().rolling(63,min_periods=63).median();parts.append(p.dropna())
 return pd.concat(parts,ignore_index=True) if parts else frame.copy()


@lru_cache(None)
def raw(period):
 blocks=[];end=pd.Timestamp(old.bars.ENDS[period])+pd.Timedelta(days=1);prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker'])
 for ticker in old.bars.TICKERS:
  path=old.bars.DIR/f'{ticker}.parquet';p=pd.read_parquet(path,columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert p.timestamp.ge('2014-01-01').all() and p.timestamp.lt(end).all();clean=old.bars.clean(p,ticker);sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest();ref=prior.loc[(period,ticker)];assert sha==ref.sha256_normalized and len(p)==ref.raw_rows and len(clean)==ref.selected_rows
  blocks.append(indicators(p,ticker));MANIFEST.append(dict(period=period,ticker=ticker,raw_rows=len(p),selected_rows=len(clean),sha256_normalized=sha))
 print('PASS 17 normalized source hashes, OHLC bounds and cutoff',period,flush=True)
 return pd.concat(blocks,ignore_index=True)


@lru_cache(None)
def history(period,n):
 require_gate(n);return centered(daily(raw(period),n))


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.frozen(period,h);x,date=old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),rows=len(p)))
  out[rule]=p
 return out


def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: mean|x|,mean|x*b| before clipping,all3h PASS',flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/INACTIVITY_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
