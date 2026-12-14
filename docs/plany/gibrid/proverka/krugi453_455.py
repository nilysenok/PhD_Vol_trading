"""Independent K456–458 sector breadth/sensitivity/own-innovation removal."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

def load(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
previous=load('krugi441_443');sector=load('sector_audit');source=previous.source
metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (453,454,455)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def projection(history,current,n):
 H=np.asarray(history,float);d=np.asarray(current,float);assert H.shape==(63,9) and d.shape==(9,) and np.isfinite(H).all() and np.isfinite(d).all() and n in RULES
 A=H[:,7];AA=np.sum(A*A)
 if AA==0:return np.zeros(3)
 loading=np.array([np.sum(A*H[:,j])/AA for j in range(9)])
 R=H-A[:,None]*loading;rd=d-d[7]*loading
 X=R[:,:7];Y=R[:,8];x=rd[:7];y=rd[8];YY=np.sum(Y*Y)
 XX=np.sum(X*X,axis=0)
 if n==453:weight=np.full(7,1/7)
 else:
  if YY==0 or np.any(XX==0):return np.zeros(3)
  XY=np.sum(X*Y[:,None],axis=0);c=XY**2/(XX*YY)
  if c.sum()==0:return np.zeros(3)
  weight=c/c.sum()
  if n==455:
   loading_own=XY/YY;X=X-Y[:,None]*loading_own;x=x-y*loading_own
 rms=np.sqrt(np.mean(X*X,axis=0))
 if np.any(rms==0):return np.zeros(3)
 z=x/rms;direction=np.sum(weight*z);strength=np.sum(weight*abs(z));spread=np.sqrt(np.sum(weight*(z-direction)**2))
 return np.clip([direction,strength,spread],-3.,3.)

def daily(stocks,indices,n):
 assert indices.columns.tolist()==list(sector.NAMES);rows=[]
 for ticker,g in stocks.groupby('ticker',sort=False):
  p=indices.join(g.set_index('date').Y,how='inner').dropna().sort_index();values=np.ascontiguousarray(p.to_numpy())
  assert not p.index.duplicated().any() and np.isfinite(values).all()
  for i in range(63,len(p)):
   x=projection(values[i-63:i],values[i],n);rows.append((ticker,p.index[i],*x))
 return pd.DataFrame(rows,columns=['ticker','date','x1','x2','x3'])

@lru_cache(None)
def indices(period):
 require=sector.DOC/'proverka/sector_VERDIKT.md';assert require.is_file()
 end=source.old.bars.ENDS[period];stop=pd.Timestamp(end)+pd.Timedelta(days=1);series=[]
 inventory=pd.read_csv(sector.DOC/'sector/INVENTORY.csv').set_index(['end','name'])
 for name in sector.NAMES:
  raw=pq.read_table(sector.ARCHIVE/f'{name}.parquet',columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',stop.strftime('%Y-%m-%d')),('end','<',stop.strftime('%Y-%m-%d'))]).to_pandas()
  assert pd.to_datetime(raw.begin).ge('2014-01-01').all() and pd.to_datetime(raw.begin).lt(stop).all() and pd.to_datetime(raw.end).lt(stop).all()
  days=sector.daily(raw);checksum=sector.sha(days);expected=inventory.loc[(str(end),name)]
  assert checksum==expected.sha256 and len(days)==expected.days and len(raw)==expected.bars
  values=pd.Series(np.log(days.r.to_numpy()/days.e.to_numpy()),index=pd.DatetimeIndex(days.date),name=name);series.append(values)
  MANIFEST.append(dict(period=period,kind=name,raw_rows=len(raw),daily_rows=len(days),first=str(days.date.min()),last=str(days.date.max()),sha256_normalized=checksum))
 return pd.concat(series,axis=1).dropna().sort_index()[list(sector.NAMES)]

@lru_cache(None)
def history(period,n):
 require_gate(n);return daily(previous.stock_history(period),indices(period),n)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,date=source.old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,stored.index);np.testing.assert_allclose(own.to_numpy(),stored[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'sector direction/strength/dispersion before B clip',flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/SECTOR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame(source.old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/SECTOR_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=RULES);args=parser.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
