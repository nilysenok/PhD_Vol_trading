"""Independent K480–482 prior-only intraday stock/RVI square profiles."""
from pathlib import Path
from functools import lru_cache
from collections import deque
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked471',Path(__file__).with_name('krugi471_473.py'));previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
source=previous.source;metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (477,478,479)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def past_profiles(values):
 values=np.asarray(values,float);assert values.ndim==2 and np.isfinite(values).all();square=values*values;totals=square.sum(axis=1);assert (totals>0).all()
 shares=square/totals[:,None];out=np.full_like(values,np.nan)
 for i in range(63,len(values)):out[i]=shares[i-63:i].mean(axis=0)
 return out

def transform(values,profile):
 values=np.asarray(values,float);profile=np.asarray(profile,float);assert values.shape==profile.shape and np.isfinite(profile).all() and (profile>=0).all()
 m=values.shape[-1];return values/np.sqrt((1+m*profile)/2)

def prepared(stocks,rvigrid,universe=previous.previous.old.bars.TICKERS):
 p=stocks.copy();assert not p.duplicated(['ticker','timestamp']).any();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;assert np.isin(p.minute,np.arange(600,1101,10)).all()
 zall=np.log(rvigrid.to_numpy()[:,1:]/rvigrid.to_numpy()[:,:-1]);W=previous.variance50(zall);valid=W>0;zall=zall[valid];dates=rvigrid.index[valid];pz=past_profiles(zall);position={d:i for i,d in enumerate(dates)}
 history={t:deque(maxlen=63) for t in universe};out=[]
 for date,block in p.groupby('date',sort=True):
  j=position.get(date)
  if j is None:continue
  grid=block.pivot(index='ticker',columns='minute',values='r').reindex(index=list(universe),columns=np.arange(600,1101,10));grid=grid.loc[np.isfinite(grid).all(axis=1)]
  if len(grid)<13:continue
  raw=np.ascontiguousarray(grid.to_numpy());V=previous.previous.variance(raw);keep=V>0
  if keep.sum()<13:continue
  raw=raw[keep];tickers=grid.index.to_numpy()[keep];profiles=[];eligible=[]
  # Both profiles use only earlier eligible dates, never this day's square shares.
  for ticker,r in zip(tickers,raw):
   q=history[ticker];eligible.append(len(q)==63);profiles.append(np.mean(np.asarray(q),axis=0) if len(q)==63 else np.full(51,np.nan))
  for ticker,r in zip(tickers,raw):history[ticker].append(r*r/np.sum(r*r))
  eligible=np.asarray(eligible)
  if eligible.sum()<13 or not np.isfinite(pz[j]).all():continue
  out.append((date,tickers[eligible],raw[eligible],zall[j],np.asarray(profiles)[eligible],pz[j]))
 return out

def energies(r,L,z,W):
 square=r*r;J=square>L[:,None];impulse=z*z>9*W
 excess=np.where(J[:,1:]&impulse[None,:],square[:,1:]-L[:,None],0.);product=r[:,1:]*z[None,:];count=J[:,1:].sum(axis=0)
 C=np.minimum(square,L[:,None]).sum(axis=1);opposite=np.where(product<0,excess,0.).sum(axis=1);same=np.where(product>0,excess,0.).sum(axis=1);shared=np.where(count[None,:]>=2,excess,0.).sum(axis=1)
 return np.column_stack([C,opposite,same,shared])

def moments(r,z,profile_r,profile_z,n):
 assert n in RULES
 R=transform(r,profile_r) if n in (477,479) else r;Z=transform(z,profile_z) if n in (478,479) else z
 V=previous.previous.variance(R);W=previous.variance50(np.asarray(Z)[None,:])[0]
 assert (V>0).all() and W>0
 return energies(R,9*V,Z,W)

def daily(items,n):
 rows=[]
 for date,tickers,r,z,pr,pz in items:
  block=pd.DataFrame(moments(r,z,pr,pz,n),columns=['Cday','E1','E2','E3']);block['date']=date;block['ticker']=tickers;rows.append(block)
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['ticker','date','Cday','E1','E2','E3'])

@lru_cache(None)
def input_days(period):return prepared(previous.previous.old.raw(period),previous.rvi(period))

@lru_cache(None)
def history(period,n):require_gate(n);return daily(input_days(period),n)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,date=previous.query_features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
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
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(previous.MANIFEST).to_csv(ROOT/f'proverka/RVI{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame(previous.previous.old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/PROFILE_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=RULES);args=parser.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
