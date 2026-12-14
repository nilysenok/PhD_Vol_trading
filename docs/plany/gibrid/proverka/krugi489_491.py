"""Independent K492–494 elapsed unchanged RVI intervals, no author imports."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked474',Path(__file__).with_name('krugi474_476.py'));previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
source=previous.source;metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (489,490,491)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[];IDENTITY=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual CHANNELS signal and REZ'

def durations(z):
 z=np.asarray(z,float);assert z.ndim==1 and len(z)==50 and np.isfinite(z).all();result=np.zeros(50,dtype=int);run=0
 for j,value in enumerate(z):
  result[j]=run;run=run+1 if value==0 else 0
 return result

def duration_weight(d,n):
 assert n in RULES;d=np.asarray(d);assert (d>=0).all()
 return (d==0).astype(float) if n==489 else (d>0).astype(float) if n==490 else 1/(1+d)

def moments(r,L,z,W,n):
 r=np.asarray(r,float);L=np.asarray(L,float);z=np.asarray(z,float);assert r.ndim==2 and r.shape[1]==51 and L.shape==(len(r),) and z.shape==(50,)
 square=r*r;J=square>L[:,None];strong=z*z>9*W;mask=J[:,1:]&strong[None,:];extra=np.where(mask,square[:,1:]-L[:,None],0.);product=r[:,1:]*z;counts=J[:,1:].sum(axis=0)
 def weighted(w):
  value=extra*w
  return np.column_stack([np.where(product<0,value,0.).sum(axis=1),np.where(product>0,value,0.).sum(axis=1),np.where(counts[None,:]>=2,value,0.).sum(axis=1)])
 d=durations(z);C=np.minimum(square,L[:,None]).sum(axis=1);raw=previous.moments(r,L,z,W,474)
 first=weighted(duration_weight(d,489));second=weighted(duration_weight(d,490));np.testing.assert_allclose(first+second,raw[:,1:],rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(C,raw[:,0])
 out=weighted(duration_weight(d,n))
 if n==491:assert (out<=raw[:,1:]+1e-14+1e-12*abs(raw[:,1:])).all()
 IDENTITY.append(float(abs(first+second-raw[:,1:]).max()))
 return np.column_stack([C,out])

def daily(stocks,rvigrid,n,universe=previous.previous.old.bars.TICKERS):
 p=stocks.copy();assert not p.duplicated(['ticker','timestamp']).any();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;assert np.isin(p.minute,np.arange(600,1101,10)).all();rows=[]
 zall=np.log(rvigrid.to_numpy()[:,1:]/rvigrid.to_numpy()[:,:-1]);Wall=previous.variance50(zall);pos={date:i for i,date in enumerate(rvigrid.index)}
 for date,block in p.groupby('date',sort=True):
  i=pos.get(date)
  if i is None or Wall[i]==0:continue
  grid=block.pivot(index='ticker',columns='minute',values='r').reindex(index=list(universe),columns=np.arange(600,1101,10));grid=grid.loc[np.isfinite(grid).all(axis=1)]
  if len(grid)<13:continue
  r=np.ascontiguousarray(grid.to_numpy());V=previous.previous.variance(r);good=V>0
  if good.sum()<13:continue
  values=moments(r[good],9*V[good],zall[i],Wall[i],n);out=pd.DataFrame(values,columns=['Cday','E1','E2','E3']);out['date']=date;out['ticker']=grid.index.to_numpy()[good];rows.append(out)
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['ticker','date','Cday','E1','E2','E3'])

@lru_cache(None)
def history(period,n):require_gate(n);return daily(previous.previous.old.raw(period),previous.rvi(period),n)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,date=previous.query_features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  control=pd.read_parquet(DATA/f'krug_474/H474_{rule}_{period}_h{h}.parquet',columns=['source_date']);pd.testing.assert_series_equal(p.source_date,control.source_date,check_names=False,check_exact=True)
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
 channels(n);pd.DataFrame(previous.MANIFEST).to_csv(ROOT/f'proverka/RVI{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame(previous.previous.old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/DURATION_NUMERICS_{n}.csv',index=False)
 print('PASS energy partition489+490=474 before contrast; C unchanged; max',max(IDENTITY,default=0.),flush=True)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=RULES);args=parser.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
