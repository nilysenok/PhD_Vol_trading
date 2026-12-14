"""Independent K486–488 unsigned source paths and opposing cancellation."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
source=load('krugi411_413');slopes=load('krugi165_167')
metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES={n:('P5','P22','P63') for n in (483,484,485)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for root CHANNELS signal, then explicit --channels-approved'


def raw_parts(base):
 K=base.f_harj.to_numpy();U=base.w.to_numpy()*K+(1-base.w.to_numpy())*base.L.to_numpy();F0=base[BASE].to_numpy();M=base.M.to_numpy()
 assert np.isfinite(F0).all() and (F0>0).all()
 raw=np.column_stack([(U-K)/F0,(M-1)*U/F0,(F0-M*U)/F0]);np.testing.assert_allclose(raw.sum(axis=1),1-K/F0,rtol=1e-12,atol=1e-14)
 return raw


def mechanisms(r,s):
 r=np.asarray(r,float);s=np.asarray(s,float);opposed=(r*s)<0
 cancellation=np.where(opposed,np.minimum(np.abs(r),np.abs(s)),0.)
 np.testing.assert_allclose(2*cancellation,np.abs(r)+np.abs(s)-np.abs(r+s),rtol=1e-12,atol=1e-14)
 before=np.column_stack([np.maximum(r,0.),np.maximum(-r,0.),cancellation])
 return before/(1+before)


def features(base,n):
 raw=raw_parts(base);j={483:0,484:1,485:2}[n];r=raw[:,j];s=raw[:,[k for k in range(3) if k!=j]].sum(axis=1)
 return mechanisms(r,s)


def apply(base,B):
 U=base.w*base.f_harj+(1-base.w)*base.L
 return base.C*(base.M*U*np.exp(B)+base.D)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x=features(base,n);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;name=f'H{n}_{rule}';p[name]=apply(p,B)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out


def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'compressed nonnegative inputs and contributions before B clip',flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/SOURCE_PATH_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);p.add_argument('--channels-approved',action='store_true');args=p.parse_args();assert args.channels_approved,'Explicit root CHANNELS readiness required';APPROVED.update(args.n)
 for n in args.n:audit(n)
