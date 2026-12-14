"""Independent K444–446: external-factor projections after removing IMOEX."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

def load(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
source=load('krugi411_413');external=load('krugi108_110');location=load('krugi117_119')
metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES={n:('P5','P22','P63') for n in (441,442,443)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def stock_daily(frame):
 assert not frame.duplicated(['ticker','timestamp']).any();rows=[]
 for ticker,g in frame.groupby('ticker',sort=False):
  p=g[['timestamp','r']].copy();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60
  matrix=p.pivot(index='date',columns='minute',values='r').reindex(columns=np.arange(600,1101,10)).sort_index()
  good=matrix.notna().all(axis=1)&p.groupby('date').size().reindex(matrix.index).eq(51)&np.isfinite(matrix.to_numpy()).all(axis=1)
  matrix=matrix.loc[good];value=np.sum(np.ascontiguousarray(matrix.to_numpy()),axis=1)
  rows.append(pd.DataFrame({'ticker':ticker,'date':matrix.index,'Y':value}))
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['ticker','date','Y'])

def projection(history,current,n):
 H=np.ascontiguousarray(history,dtype=float);d=np.ascontiguousarray(current,dtype=float)
 assert H.shape==(63,5) and d.shape==(5,) and np.isfinite(H).all() and np.isfinite(d).all()
 A=H[:,3];den=np.sum(A*A);out=np.zeros(3)
 if den==0:return out
 bx=np.sum(A[:,None]*H[:,:3],axis=0)/den;by=np.sum(A*H[:,4])/den
 X=H[:,:3]-A[:,None]*bx;Y=H[:,4]-A*by
 sx=np.sqrt(np.mean(X*X,axis=0));sy=np.sqrt(np.mean(Y*Y))
 if sy==0:return out
 xx=d[:3]-d[3]*bx;yy=d[4]-d[3]*by;valid=sx>0
 beta=np.divide(np.sum(X*Y[:,None],axis=0),np.sum(X*X,axis=0),out=np.zeros(3),where=valid)
 if n==441:np.divide(abs(xx),sx,out=out,where=valid)
 elif n==442:out[valid]=abs(beta[valid]*xx[valid])/sy
 else:
  assert n==443;out[valid]=(abs(yy-beta[valid]*xx[valid])-abs(yy))/sy
 return np.clip(out,-3.,3.)

def daily(stocks,factors,n):
 assert factors.columns.tolist()==['U','C','B','A'];rows=[]
 for ticker,g in stocks.groupby('ticker',sort=False):
  p=g.set_index('date').Y.to_frame().join(factors,how='inner').dropna().sort_index()
  values=np.ascontiguousarray(p[['U','C','B','A','Y']].to_numpy());assert np.isfinite(values).all()
  for i in range(63,len(p)):
   x=projection(values[i-63:i],values[i],n)
   rows.append((ticker,p.index[i],*x))
 return pd.DataFrame(rows,columns=['ticker','date','x1','x2','x3'])

@lru_cache(None)
def factors(period):
 end=pd.Timestamp(source.old.bars.ENDS[period])+pd.Timedelta(days=1);series=[]
 for name,instrument,sign in [('U','RVI',1),('C','CNYRUB_TOM',1),('B','RGBI',-1),('A','IMOEX',-1)]:
  path=external.BARS if instrument=='RVI' else location.DIR/f'{instrument}.parquet'
  #Both endpoints bounded before materialization; no reading or hashing whole archives.
  raw=pq.read_table(path,columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',end.strftime('%Y-%m-%d')),('end','<',end.strftime('%Y-%m-%d'))]).to_pandas()
  begins=pd.to_datetime(raw.begin);ends=pd.to_datetime(raw.end)
  assert begins.ge('2014-01-01').all() and begins.lt(end).all() and ends.lt(end).all()
  stats=external.daily_statistics(raw);value=sign*np.log(stats.r/stats.e);value.name=name;series.append(value)
  MANIFEST.append(dict(period=period,kind=instrument,raw_rows=len(raw),daily_rows=len(value),first=str(value.index.min()),last=str(value.index.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()))
 return pd.concat(series,axis=1)[['U','C','B','A']].dropna().sort_index()

@lru_cache(None)
def stock_history(period):return stock_daily(source.old.raw(period))

@lru_cache(None)
def history(period,n):
 require_gate(n);return daily(stock_history(period),factors(period),n)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,date=source.old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),rows=len(p)))
  out[rule]=p
 return out

def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,stored.index);np.testing.assert_allclose(own.to_numpy(),stored[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'U/C/B projections, all3h',flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/FACTORS{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame(source.old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/FACTOR_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=RULES);args=parser.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
