"""Independent K417–419 compensated strictly prior maturity innovations."""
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
RULES={n:('P5','P22','P63') for n in (414,415,416)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


def level_matrix(stream,h,n,universe):
 assert n in (414,415,416)
 p=stream[['ticker','tp','rv',BASE]].copy().sort_values(['tp','ticker'],kind='stable')
 p['z']=p.rv/p[BASE];assert np.isfinite(p.z).all() and p.z.gt(0).all()
 duplicates=p.duplicated(['ticker','tp'],keep=False)
 if duplicates.any():assert p.loc[duplicates].groupby(['ticker','tp']).z.nunique().eq(1).all()
 p=p.drop_duplicates(['ticker','tp']);dates=pd.DatetimeIndex(p.tp.unique()).sort_values()
 state={t:0. for t in universe};count={t:0 for t in universe};j_sum={t:0. for t in universe};z2_sum={t:0. for t in universe}
 total_j=0.;total_count=0;out=[];alpha=1/np.sqrt(1+h)
 for date,block in p.groupby('tp',sort=True):
  # Freeze every compensation/scale before any outcome of this day.
  global_correction=total_j/(17+total_count);updates=[]
  for row in block.itertuples(index=False):
   z=row.z;ticker=row.ticker;s=(z-1)/(z+1);j=(z-1)**2/(2*(z+1))
   if n==414:signal=s+global_correction
   elif n==415:signal=s+(j_sum[ticker]+17*global_correction)/(17+count[ticker])
   else:
    Q=np.sqrt((17+z2_sum[ticker])/(17+count[ticker]));signal=(z-1)/(1+Q)
   updates.append((ticker,(1-alpha)*state[ticker]+alpha*signal,j,z*z))
  for ticker,value,j,z2 in updates:state[ticker]=value
  for ticker,value,j,z2 in updates:
   count[ticker]+=1;j_sum[ticker]+=j;z2_sum[ticker]+=z2;total_j+=j;total_count+=1
  out.append([state[t] for t in universe])
 return pd.DataFrame(out,index=dates,columns=list(universe))


def query_features(query,levels):
 pos=levels.index.searchsorted(query.date,side='left');values=np.vstack([np.zeros((1,len(levels.columns))),levels.to_numpy()])[pos]
 own=np.array([levels.columns.get_loc(t) for t in query.ticker]);common=np.array([np.median(np.delete(v,i)) for v,i in zip(values,own)])
 local=values[np.arange(len(query)),own]-common;x=np.column_stack([common,local,common*local])
 dates=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');valid=pos>0;dates[valid]=levels.index.to_numpy()[pos[valid]-1]
 assert (dates[valid]<query.date.to_numpy()[valid]).all()
 return x,dates


@lru_cache(None)
def stream(period,h):
 p=old.old.frozen(period,h).copy();path=DATA/f'krug_152/{BASE}_{period}_h{h}.parquet';frozen=pd.read_parquet(path)
 pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(p[col],frozen[col],rtol=1e-12,atol=1e-14);p[col]=frozen[col].to_numpy()
 assert p.tp.le('2026-02-03').all()
 MANIFEST.append(dict(period=period,h=h,rows=len(p),min_tp=str(p.tp.min()),max_tp=str(p.tp.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(p[['ticker','date','tp','rv',BASE]],index=False).to_numpy().tobytes()).hexdigest()))
 return p


@lru_cache(None)
def history(period,h,n):
 require_gate(n);return level_matrix(stream(period,h),h,n,old.bars.TICKERS)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=stream(period,h);x,date=query_features(base,history(period,h,n));fit=base.copy();fit['F']=base[BASE];out={}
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
 channels(n)
 pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/STREAM{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/COMPENSATION_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
