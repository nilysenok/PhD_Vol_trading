"""Independent K441–443 causal log-confirmation; author implementation not imported."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('independent426',Path(__file__).with_name('krugi426_428.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (438,439,440)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[];MANIFEST=[]

def require_gate(n):
 assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def lookup(dates,contributions,query):
 """Sum one scalar per mature date, strictly before each query date."""
 if not len(dates):return np.zeros(len(query))
 rows=pd.DataFrame({'u':np.asarray(dates),'value':np.asarray(contributions,float)})
 totals=rows.groupby('u',sort=True).value.sum().cumsum()
 positions=totals.index.searchsorted(query,side='left')
 return np.r_[0.,totals.to_numpy()][positions]

def confirmation(p,forecast,n,history_mask=None,direct=False):
 assert n in RULES and not p.duplicated(['ticker','tp']).any()
 rv=p.rv.to_numpy(float);F0=p[BASE].to_numpy(float);F1=np.asarray(forecast,float)
 assert np.isfinite(np.column_stack([rv,F0,F1])).all() and (np.column_stack([rv,F0,F1])>0).all()
 z0=rv/F0;z1=rv/F1
 delta=(z0-np.log(z0)-1)-(z1-np.log(z1)-1) if direct else z0-z1-np.log(F1/F0)
 v=delta/(1+abs(delta));assert (abs(v)<1).all()
 rows=p[['ticker','date','tp','B']].reset_index(drop=True).copy();rows['v']=v;rows['sgn']=np.sign(rows.B).astype(int)
 L=np.zeros(len(rows));query=rows.date.to_numpy()
 hist=rows if history_mask is None else rows.loc[np.asarray(history_mask,bool)]
 if n==438:
  m=hist.groupby('tp',sort=True).v.mean();L=lookup(m.index,np.log1p(m.to_numpy()),query)
 elif n==439:
  for ticker,ix in rows.groupby('ticker',sort=False).indices.items():
   q=hist.loc[hist.ticker.eq(ticker)];L[ix]=lookup(q.tp,np.log1p(q.v.to_numpy()),rows.iloc[ix].date)
 else:
  for sign in (-1,1):
   subset=hist.loc[hist.sgn.eq(sign)];m=subset.groupby('tp',sort=True).v.mean()
   market=lookup(m.index,np.log1p(m.to_numpy()),query)
   for ticker,ix in rows.groupby('ticker',sort=False).indices.items():
    ix=ix[rows.sgn.to_numpy()[ix]==sign];q=subset.loc[subset.ticker.eq(ticker)]
    personal=lookup(q.tp,np.log1p(q.v.to_numpy()),rows.iloc[ix].date)
    L[ix]=.5*(market[ix]+personal)
 a=1-np.exp(-np.maximum(0.,L)) if direct else -np.expm1(-np.maximum(0.,L))
 if n==440:a[rows.sgn.to_numpy()==0]=0.
 assert np.isfinite(a).all() and ((a>=0)&(a<=1)).all()
 return a,L,v

@lru_cache(None)
def source(period,h,rule):
 path=DATA/f'krug_437/H437_{rule}_{period}_h{h}.parquet';p=pd.read_parquet(path)
 assert p.date.lt(p.tp).all() and p.tp.le('2026-02-03').all()
 MANIFEST.append(dict(period=period,h=h,rule=rule,rows=len(p),path=str(path.relative_to(DATA)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 return p

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);out={}
 for rule in RULES[n]:
  p=source(period,h,rule).copy();a,L,v=confirmation(p,p[f'H437_{rule}'],n)
  valid=p.source_date.notna();assert p.loc[valid,'source_date'].lt(p.loc[valid,'date']).all()
  cutoff=pd.Timestamp('2019-07-01' if period=='T2019' else '2022-01-01');mask=p.date.le(cutoff).to_numpy();future=p.tp.ge(cutoff).to_numpy()
  changed=p.copy();changed.loc[future,'rv']*=3.
  np.testing.assert_array_equal(a[mask],confirmation(changed,p[f'H437_{rule}'],n)[0][mask])
  np.testing.assert_array_equal(a[mask],confirmation(p,p[f'H437_{rule}'],n,~future)[0][mask])
  p[['b1','b2','b3']]=np.repeat(a[:,None],3,axis=1);p['B']=a*p.B.to_numpy()
  # The numerical application order is frozen by application186, not F0*exp(B).
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('ticker','date','tp','rv','source_date',BASE,'x1','x2','x3'):
   pd.testing.assert_series_equal(p[col],saved[col],check_names=False,check_exact=True)
  for col in ('b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  for col,value in [('trust',a),('a',a),('L_confirm',L),('confirmation',L),('v',v)]:
   if col in saved:np.testing.assert_allclose(value,saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_da=float(abs(a-saved.b1).max()),max_dB=float(abs(p.B-saved.B).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: mean|x|, mean|a*x| all3h PASS',flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n)
 pd.DataFrame(MANIFEST).drop_duplicates(['period','h','rule']).to_csv(ROOT/f'proverka/CONFIRM{n}_INPUT_AUDIT.csv',index=False)
 pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/CONFIRM_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=RULES);args=parser.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
