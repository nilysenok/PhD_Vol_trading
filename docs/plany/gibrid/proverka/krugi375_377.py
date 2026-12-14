"""Independent overlapping intraday non-overlapping-block persistence, K378–380."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi318_320');bars=load('krugi111_113')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (375,376,377)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):
 assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file(),'Wait for published REZ of this individual round'


def persistence(matrix):
 values=np.asarray(matrix,float);assert values.ndim==2 and values.shape[1]==51 and np.isfinite(values).all()
 result=[]
 for b in (1,4,16):
  #Independent cumulative sums rather than authors' expected convolution.
  integral=np.concatenate([np.zeros((len(values),1)),np.cumsum(values,axis=1)],axis=1)
  starts=np.arange(52-2*b);A=integral[:,starts+b]-integral[:,starts];B=integral[:,starts+2*b]-integral[:,starts+b]
  numerator=2*np.sum(A*B,axis=1);denominator=np.sum(A*A+B*B,axis=1)
  result.append(np.divide(numerator,denominator,out=np.zeros(len(values)),where=denominator>0))
 out=np.column_stack(result);assert (abs(out)<=1+1e-14).all();return out


def daily(frame,n,universe=bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any()
 table=frame.pivot(index='timestamp',columns='ticker',values='r').reindex(columns=list(universe)).sort_index()
 minutes=(table.index-table.index.normalize()).total_seconds()/60
 assert np.isin(minutes,np.arange(600,1101,10)).all(),'Off-grid timestamp'
 total=table.sum(axis=1);count=table.notna().sum(axis=1);out=[]
 for ticker in universe:
  own=table[ticker];others=count-own.notna().astype(int)
  market=((total-own.fillna(0.))/others).where(others.ge(12))
  value=own if n==375 else market if n==376 else own-market if n==377 else None
  assert value is not None
  p=pd.DataFrame({'timestamp':value.index,'value':value.to_numpy()});p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60
  grid=p.pivot(index='date',columns='minute',values='value').reindex(columns=np.arange(600,1101,10)).sort_index()
  grid=grid.loc[np.isfinite(grid.to_numpy()).all(axis=1)]
  x=persistence(grid.to_numpy());block=pd.DataFrame(x,columns=['x1','x2','x3']);block['ticker']=ticker;block['date']=grid.index.to_numpy();out.append(block)
 return pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=['ticker','date','x1','x2','x3'])


def features(query,data,h):
 x=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=data.loc[data.ticker.eq(ticker)].sort_values('date')
  if p.empty:continue
  means=p[['x1','x2','x3']].rolling(h,min_periods=h).mean().fillna(0.).to_numpy();pos=p.date.searchsorted(query.iloc[ix].date,side='left')
  x[ix]=np.vstack([np.zeros((1,3)),means])[pos];valid=pos>0;rows=ix[valid];observed[rows]=p.date.to_numpy()[pos[valid]-1]
 valid=~pd.isna(observed);age=np.zeros(len(query));age[valid]=(query.date.to_numpy()[valid]-observed[valid])/np.timedelta64(1,'D');x[age>7]=0.
 assert (observed[valid]<query.date.to_numpy()[valid]).all()
 return x,observed


@lru_cache(None)
def raw(period):
 blocks=[];end=pd.Timestamp(bars.ENDS[period])+pd.Timedelta(days=1)
 prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker'])
 for ticker in bars.TICKERS:
  path=bars.DIR/f'{ticker}.parquet';p=pd.read_parquet(path,columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
  assert p.timestamp.ge('2014-01-01').all() and p.timestamp.lt(end).all();clean=bars.clean(p,ticker)
  sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest();ref=prior.loc[(period,ticker)]
  assert sha==ref.sha256_normalized and len(p)==ref.raw_rows and len(clean)==ref.selected_rows
  MANIFEST.append(dict(period=period,ticker=ticker,raw_rows=len(p),selected_rows=len(clean),last=str(clean.timestamp.max()),sha256_normalized=sha));blocks.append(clean[['ticker','timestamp','r']])
 print('PASS 17 normalized source hashes and cutoff',period,flush=True)
 return pd.concat(blocks,ignore_index=True)


@lru_cache(None)
def history(period,n):
 require_gate(n);return daily(raw(period),n)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.frozen(period,h);x,date=features(base,history(period,n),h);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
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
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: mean|x|, mean|x*b| before clipping,all3h PASS',flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/PERSISTENCE_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
