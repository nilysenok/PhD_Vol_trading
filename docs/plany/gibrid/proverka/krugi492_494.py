"""Independent K495–497 market impulse around flat/roundtrip stock bars."""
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
RULES={n:('P5','P22','P63') for n in (492,493,494)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


base_source=load('krugi411_413')


def market(table,ticker):
 others=table.drop(columns=ticker);return others.mean(axis=1).where(others.notna().sum(axis=1).ge(12))


def moments(r,m,flag,n):
 r=np.asarray(r,float);m=np.asarray(m,float);flag=np.asarray(flag,bool);assert r.shape==m.shape==flag.shape and r.shape[1]==51
 if n in (492,494):i=np.arange(50);j=i+1
 else:assert n==493;i=np.arange(1,51);j=i-1
 selected=flag[:,i];E=np.sum(m*m+r*r,axis=1)
 numerator=np.column_stack([np.where(selected,m[:,i]**2,0.).sum(axis=1),2*np.where(selected,m[:,i]*r[:,j],0.).sum(axis=1),np.where(selected,r[:,j]**2,0.).sum(axis=1)])
 out=np.divide(numerator,E[:,None],out=np.zeros_like(numerator),where=E[:,None]>0);assert np.isfinite(out).all();assert (np.abs(out)<=1+1e-12).all()
 return out


def daily(frame,n,universe=old.bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any();tables={name:frame.pivot(index='timestamp',columns='ticker',values=name).reindex(columns=list(universe)).sort_index() for name in ('r','F','Q')};blocks=[]
 for ticker in universe:
  grids=[]
  for value in (tables['r'][ticker],market(tables['r'],ticker),tables['F'][ticker],tables['Q'][ticker]):
   p=pd.DataFrame({'timestamp':value.index,'value':value.to_numpy()});p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;assert np.isin(p.minute,np.arange(600,1101,10)).all()
   grids.append(p.pivot(index='date',columns='minute',values='value').reindex(columns=np.arange(600,1101,10)).sort_index())
  valid=np.logical_and.reduce([np.isfinite(g.to_numpy()).all(axis=1) for g in grids]);grids=[g.loc[valid] for g in grids]
  r,m,F,Q=[np.ascontiguousarray(g.to_numpy()) for g in grids];x=moments(r,m,Q if n==494 else F,n);block=pd.DataFrame(x,columns=['x1','x2','x3']);block['ticker']=ticker;block['date']=grids[0].index.to_numpy();blocks.append(block)
 return pd.concat(blocks,ignore_index=True)


def centered(frame):
 parts=[]
 for ticker,p in frame.groupby('ticker',sort=False):
  p=p.sort_values('date').copy();values=p[['x1','x2','x3']];p[['x1','x2','x3']]=values-values.shift().rolling(63,min_periods=63).median();parts.append(p.dropna())
 return pd.concat(parts,ignore_index=True) if parts else frame.copy()


def annotate(p,ticker):
 p=p.copy();prices=p[['open','high','low','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
 assert p.low.le(p.open).all() and p.low.le(p.close).all() and p.high.ge(p.open).all() and p.high.ge(p.close).all()
 p['r']=np.log(p.close/p.open);p['F']=p.high.eq(p.low).astype(float);p['Q']=(p.high.gt(p.low)&p.open.eq(p.close)).astype(float);p['ticker']=ticker
 return p[['ticker','timestamp','r','F','Q']]


@lru_cache(None)
def raw(period):
 blocks=[];end=pd.Timestamp(old.bars.ENDS[period])+pd.Timedelta(days=1);prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker'])
 for ticker in old.bars.TICKERS:
  path=old.bars.DIR/f'{ticker}.parquet';p=pd.read_parquet(path,columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert p.timestamp.ge('2014-01-01').all() and p.timestamp.lt(end).all();clean=old.bars.clean(p,ticker);sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest();ref=prior.loc[(period,ticker)];assert sha==ref.sha256_normalized and len(p)==ref.raw_rows and len(clean)==ref.selected_rows
  minute=(p.timestamp-p.timestamp.dt.normalize()).dt.total_seconds()/60;p=p.loc[minute.between(600,1100)].copy();assert np.isin(minute.loc[p.index],np.arange(600,1101,10)).all()
  selected=annotate(p,ticker);np.testing.assert_array_equal(selected.r,clean.r);blocks.append(selected)
  MANIFEST.append(dict(period=period,ticker=ticker,raw_rows=int(ref.raw_rows),selected_rows=len(p),sha256_normalized=sha))
 print('PASS 17 normalized source hashes, OHLC bounds/grid and cutoff',period,flush=True)
 return pd.concat(blocks,ignore_index=True)


@lru_cache(None)
def history(period,n):
 require_gate(n);return centered(daily(raw(period),n))


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=base_source.stream(period,h);x,date=old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  if n in (493,494):
   reference=pd.read_parquet(DATA/f'krug_492/H492_{rule}_{period}_h{h}.parquet');pd.testing.assert_series_equal(saved.source_date,reference.source_date,check_names=False,check_exact=True)
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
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
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/PAUSE_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);p.add_argument('--channels-approved',action='store_true');args=p.parse_args();assert args.channels_approved,'Explicit root CHANNELS readiness required';APPROVED.update(args.n)
 for n in args.n:audit(n)
