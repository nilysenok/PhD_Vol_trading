"""Independent K459–461: sector anomalies and archive-step predictive transfer."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
previous=load('krugi453_455');source=previous.source
metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (456,457,458)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def observed(H,d):
 H=np.ascontiguousarray(H,dtype=float);d=np.ascontiguousarray(d,dtype=float)
 v=previous.projection(H,d,455);A=H[:,7];AA=np.sum(A*A);logrisk=0.
 if AA>0:
  b=np.sum(A*H[:,8])/AA;y=H[:,8]-b*A;yd=d[8]-b*d[7];YY=np.mean(y*y)
  if YY>0:logrisk=np.log1p(min(9.,yd*yd/YY))
 return v,logrisk

def centered(observations):
 p=observations.copy();cols=['v1','v2','v3','logrisk']
 values=p[cols]-p[cols].shift().rolling(63,min_periods=63).mean()
 good=values.notna().all(axis=1);result=values.loc[good].copy();result.columns=['a1','a2','a3','g'];return result

def daily(stocks,indices):
 assert indices.columns.tolist()==list(previous.sector.NAMES);rows=[]
 for ticker,g in stocks.groupby('ticker',sort=False):
  p=indices.join(g.set_index('date').Y,how='inner').dropna().sort_index();values=np.ascontiguousarray(p.to_numpy());assert np.isfinite(values).all() and not p.index.duplicated().any()
  records=[]
  for i in range(63,len(p)):
   v,logrisk=observed(values[i-63:i],values[i]);records.append((p.index[i],*v,logrisk))
  obs=pd.DataFrame(records,columns=['date','v1','v2','v3','logrisk']).set_index('date');z=centered(obs);z['ticker']=ticker;z['date']=z.index;rows.append(z.reset_index(drop=True))
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['a1','a2','a3','g','ticker','date'])

def propagation(state,h,n):
 assert h>=1 and n in RULES;rows=[];minimum=252+h
 for ticker,p in state.groupby('ticker',sort=False):
  p=p.sort_values('date');a=np.ascontiguousarray(p[['a1','a2','a3']].to_numpy());g=p.g.to_numpy()
  mean=p[['a1','a2','a3']].rolling(h,min_periods=h).mean().to_numpy()
  for i in range(minimum,len(p)):
   if n==456:x=mean[i]
   else:
    #252 exact pairs s=i-251,...,i; predecessor s-h-1.
    lag=a[i-252-h:i-h];assert lag.shape==(252,3)
    q=a[i-251:i+1] if n==457 else g[i-251:i+1,None]
    beta=np.sum(lag*q,axis=0)/(1+np.sum(lag*lag,axis=0));x=beta*a[i]
   rows.append((ticker,p.date.iloc[i],*x))
 return pd.DataFrame(rows,columns=['ticker','date','x1','x2','x3'])

@lru_cache(None)
def state(period):return daily(previous.previous.stock_history(period),previous.indices(period))

@lru_cache(None)
def history(period,h,n):
 require_gate(n);return propagation(state(period),h,n)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h)
 #Propagation already contains the complete h-specific mechanism; do not average again.
 x,date=source.old.features(base,history(period,h,n),1);fit=base.copy();fit['F']=base[BASE];out={}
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
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,stored.index);np.testing.assert_allclose(own.to_numpy(),stored[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(previous.MANIFEST).to_csv(ROOT/f'proverka/SECTOR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame(source.old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/SECTOR_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
