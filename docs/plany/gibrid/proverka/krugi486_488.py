"""Independent K489–491 maturity-filtered novelty of frozen forecast sources."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
previous=load('krugi480_482');source=previous.source
metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (486,487,488)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS and parent signal'

def levels(p):
 #Do not reassociate: exact binary64 equality is part of the rank rule.
 K=p.f_harj.to_numpy(dtype=np.float64);w=p.w.to_numpy(dtype=np.float64);L=p.L.to_numpy(dtype=np.float64);M=p.M.to_numpy(dtype=np.float64);F=p[BASE].to_numpy(dtype=np.float64)
 U=w*K+(1-w)*L
 a=(U-K)/F;b=((M-1)*U)/F;c=(F-M*U)/F
 values=np.column_stack([a/(1+abs(a)),b/(1+abs(b)),c/(1+abs(c))]);assert values.dtype==np.float64 and np.isfinite(values).all();return values

def surprise(history,hx,queries,qx,n):
 assert n in RULES and hx.shape==(len(history),3) and qx.shape==(len(queries),3)
 assert not history.duplicated(['ticker','tp']).any(),'One historical row per ticker/tp required'
 assert np.isfinite(hx).all() and np.isfinite(qx).all()
 out=np.zeros((len(queries),3));observed=np.full(len(queries),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in queries.groupby('ticker',sort=False).indices.items():
  indices=np.flatnonzero(history.ticker.to_numpy()==ticker);indices=indices[np.argsort(history.tp.to_numpy()[indices],kind='stable')]
  if not len(indices):continue
  dates=history.tp.to_numpy()[indices];v=hx[indices];pos=np.searchsorted(dates,queries.date.to_numpy()[ix],side='left');valid=pos>0;rows=ix[valid];size=pos[valid]
  observed[rows]=dates[size-1]
  if n==486:
   integral=np.vstack([np.zeros((1,3)),np.cumsum(v,axis=0)]);out[rows]=qx[rows]-integral[size]/size[:,None]
  elif n==487:out[rows]=qx[rows]-v[size-1]
  else:
   for row,count in zip(rows,size):
    past=v[:count];out[row]=(np.count_nonzero(past<qx[row],axis=0)-np.count_nonzero(past>qx[row],axis=0))/(count+1)
 valid=~pd.isna(observed);assert (observed[valid]<queries.date.to_numpy()[valid]).all();return out,observed

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);X=levels(base);x,date=surprise(base,X,base,X,n);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if n==488:np.testing.assert_array_equal(x,saved[['x1','x2','x3']].to_numpy(),err_msg='Exact binary64 rank counts')
  if 'source_date' in saved:np.testing.assert_array_equal(date,saved.source_date.to_numpy())
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,'novelty without second compression',flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(source.MANIFEST).to_csv(ROOT/f'proverka/INPUTS{n}_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/NOVELTY_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
