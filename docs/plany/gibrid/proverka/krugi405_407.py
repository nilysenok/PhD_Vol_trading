"""Independent K408–410 intraday open/previous-close boundary channels."""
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
RULES={n:('P5','P22','P63') for n in (405,406,407)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[];REPRODUCE_ZERO_V_BUG=False

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


def paired(open_,close_):
 open_=np.asarray(open_,float);close_=np.asarray(close_,float)
 assert open_.shape==close_.shape and open_.ndim==2 and open_.shape[1]==51
 assert np.isfinite(open_).all() and np.isfinite(close_).all() and (open_>0).all() and (close_>0).all()
 g=np.log(open_[:,1:]/close_[:,:-1]);all_r=np.log(close_/open_)
 r=all_r[:,1:];previous=all_r[:,:-1]
 np.testing.assert_allclose(g+r,np.log(close_[:,1:]/close_[:,:-1]),rtol=1e-12,atol=1e-14)
 return g,r,previous


def ratios(g,r,previous,n):
 g=np.asarray(g,float);r=np.asarray(r,float);previous=np.asarray(previous,float)
 assert g.shape==r.shape==previous.shape and g.shape[1]==50 and len(g)>=13
 v=np.sum(g*g+r*r,axis=1)
 if n in (405,406):
  rr=r if n==405 else previous;v=np.sum(g*g+rr*rr,axis=1)
  numer=np.column_stack([np.sum(g*g,axis=1),2*np.sum(np.where(g<0,g*rr,0.),axis=1),2*np.sum(np.where(g>0,g*rr,0.),axis=1)])
 else:
  assert n==407
  market=(g.sum(axis=0)[None,:]-g)/(len(g)-1);residual=g-market
  numer=np.column_stack([np.sum(market*market,axis=1),np.sum(residual*residual,axis=1),2*np.sum(residual*r,axis=1)])
 if n==407 and REPRODUCE_ZERO_V_BUG:return numer/np.where(v[:,None]>0,v[:,None],1.)
 return np.divide(numer,v[:,None],out=np.zeros_like(numer),where=v[:,None]>0)


def daily(frame,n,universe=old.bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any()
 p=frame.copy();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60
 p=p.loc[p.minute.between(600,1100)];assert np.isin(p.minute,np.arange(600,1101,10)).all()
 blocks=[]
 for date,group in p.groupby('date',sort=True):
  opens=group.pivot(index='ticker',columns='minute',values='open').reindex(index=list(universe),columns=np.arange(600,1101,10))
  closes=group.pivot(index='ticker',columns='minute',values='close').reindex(index=list(universe),columns=np.arange(600,1101,10))
  complete=np.isfinite(opens.to_numpy()).all(axis=1)&np.isfinite(closes.to_numpy()).all(axis=1)
  if complete.sum()<13:continue
  opens=opens.loc[complete];closes=closes.loc[complete];g,r,previous=paired(opens.to_numpy(),closes.to_numpy())
  values=ratios(g,r,previous,n);block=pd.DataFrame(values,columns=['x1','x2','x3']);block['date']=date;block['ticker']=opens.index.to_numpy();blocks.append(block)
 return pd.concat(blocks,ignore_index=True) if blocks else pd.DataFrame(columns=['ticker','date','x1','x2','x3'])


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
  minute=(p.timestamp-p.timestamp.dt.normalize()).dt.total_seconds()/60;selected=p.loc[minute.between(600,1100)].copy();selected['ticker']=ticker;blocks.append(selected[['ticker','timestamp','open','close']]);MANIFEST.append(dict(period=period,ticker=ticker,raw_rows=len(p),selected_rows=len(clean),sha256_normalized=sha))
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
 channels(n);tag=f'{n}_ERROR_REPRODUCTION' if REPRODUCE_ZERO_V_BUG else str(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/BAR{tag}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/BOUNDARY_NUMERICS_{tag}.csv',index=False)

def error_archive_path(path):
 if not isinstance(path,(str,Path)):return path
 p=Path(path);parts=list(p.parts)
 for folder in ('krug_407','deep_407'):
  if folder in parts and 'initial407' not in parts:
   idx=parts.index(folder);parts.insert(idx,'initial407');candidate=Path(*parts)
   if candidate.exists():return candidate
 return path


def admit_error_archive():
 #Only explicit reproduction redirects reads, never baseline or raw-history files.
 import json
 gate=ROOT/'proverka/ERROR_REPRODUCTION_407_INPUT_SHA.json'
 for path,digest in json.loads(gate.read_text()).items():
  actual=error_archive_path(path);assert hashlib.sha256(Path(actual).read_bytes()).hexdigest()==digest
 read_parquet,read_csv=pd.read_parquet,pd.read_csv
 def parquet(path,*args,**kwargs):return read_parquet(error_archive_path(path),*args,**kwargs)
 def csv(path,*args,**kwargs):return read_csv(error_archive_path(path),*args,**kwargs)
 pd.read_parquet=parquet;pd.read_csv=csv
 print('PASS error-reproduction archive hash gate; reads of 407 redirected to initial407',flush=True)


if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);p.add_argument('--reproduce-zero-v-bug',action='store_true');args=p.parse_args();APPROVED.update(args.n);REPRODUCE_ZERO_V_BUG=args.reproduce_zero_v_bug
 if REPRODUCE_ZERO_V_BUG:
  assert args.n==[407];print('ERROR REPRODUCTION ONLY: denominator=1 at V=0, not card-compliant',flush=True);admit_error_archive()
 for n in args.n:audit(n)
