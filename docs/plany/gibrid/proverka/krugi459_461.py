"""Independent K462–464 rolling standardized sector covariance contrasts."""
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
RULES={n:('P5','P22','P63') for n in (459,460,461)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


sector=load('sector_audit');base_source=load('krugi411_413')
import pyarrow.parquet as pq


def components(H):
 H=np.ascontiguousarray(H,dtype=float);assert H.shape==(63,9) and np.isfinite(H).all()
 A=H[:,7];AA=np.sum(A*A)
 if AA==0:return None
 loading=np.array([np.sum(A*H[:,j])/AA for j in range(9)])
 R=H-A[:,None]*loading;X=R[:,:7];Y=R[:,8];XX=np.mean(X*X,axis=0);YY=np.mean(Y*Y)
 if YY==0 or np.any(XX==0):return None
 Z=X/np.sqrt(XX);u=Y/np.sqrt(YY)
 matrix=np.einsum('ti,tj->ij',Z,Z)+np.eye(7);rhs=np.einsum('ti,t->i',Z,u);b=np.linalg.solve(matrix,rhs)
 f=np.einsum('ij,j->i',Z,b);e=u-f;diagonal=np.sum((Z*b)**2,axis=1);full=f*f
 return diagonal,full,full-diagonal,e*e,2*f*e,u*u


def projection(H,h,n):
 assert h in (1,5,22) and n in (459,460,461)
 parts=components(H)
 if parts is None:return np.zeros(3)
 first=parts[0] if n==459 else parts[1] if n==460 else parts[2]
 V=np.column_stack([first,parts[3],parts[4]]);D=V[-h:].mean(axis=0)-V.mean(axis=0)
 return D/(1+np.abs(D))


def query_features(query,panels,h,n):
 x=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=panels[ticker];values=np.ascontiguousarray(p.to_numpy());position=p.index.searchsorted(query.iloc[ix].date,side='left')
  for i,pos in zip(ix,position):
   if pos<63:continue
   last=p.index[pos-1];observed[i]=last.to_datetime64();assert last<query.date.iloc[i]
   if (query.date.iloc[i]-last).days>7:continue
   x[i]=projection(values[pos-63:pos],h,n)
 return x,observed


@lru_cache(None)
def indices(period):
 assert (ROOT/'proverka/sector_VERDIKT.md').is_file()
 end=old.bars.ENDS[period];stop=pd.Timestamp(end)+pd.Timedelta(days=1);series=[];inventory=pd.read_csv(ROOT/'sector/INVENTORY.csv').set_index(['end','name'])
 for name in sector.NAMES:
  raw=pq.read_table(sector.ARCHIVE/f'{name}.parquet',columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',stop.strftime('%Y-%m-%d')),('end','<',stop.strftime('%Y-%m-%d'))]).to_pandas()
  assert pd.to_datetime(raw.begin).ge('2014-01-01').all() and pd.to_datetime(raw.begin).lt(stop).all() and pd.to_datetime(raw.end).lt(stop).all()
  days=sector.daily(raw);checksum=sector.sha(days);expected=inventory.loc[(str(end),name)]
  assert checksum==expected.sha256 and len(days)==expected.days and len(raw)==expected.bars
  series.append(pd.Series(np.log(days.r.to_numpy()/days.e.to_numpy()),index=pd.DatetimeIndex(days.date),name=name))
  MANIFEST.append(dict(period=period,kind=name,raw_rows=len(raw),daily_rows=len(days),last=str(days.date.max()),sha256_normalized=checksum))
 return pd.concat(series,axis=1).dropna().sort_index()[list(sector.NAMES)]


@lru_cache(None)
def panels(period):
 stocks=old.raw(period);sectors=indices(period);out={}
 for ticker,p in stocks.groupby('ticker',sort=False):
  p=p.copy();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;assert np.isin(p.minute,np.arange(600,1101,10)).all()
  grid=p.pivot(index='date',columns='minute',values='r').reindex(columns=np.arange(600,1101,10)).dropna();Y=grid.sum(axis=1).rename('Y');frame=sectors.join(Y,how='inner').dropna().sort_index();assert np.isfinite(frame).all(axis=None)
  out[ticker]=frame;MANIFEST.append(dict(period=period,kind=ticker,common_dates=len(frame),last=str(frame.index.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes()).hexdigest()))
 return out


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=base_source.stream(period,h);x,date=query_features(base,panels(period),h,n);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  if n in (460,461):
   reference=pd.read_parquet(DATA/f'krug_459/H459_{rule}_{period}_h{h}.parquet');pd.testing.assert_series_equal(saved.source_date,reference.source_date,check_names=False,check_exact=True);np.testing.assert_array_equal(saved[['x2','x3']],reference[['x2','x3']])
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
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/SECTOR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/COVARIANCE_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
