"""K442R independent repeat439; run only after the explicit repeat-ready signal."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import shutil
import numpy as np
import pandas as pd

def load(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=load('krugi438_440');decimal=load('krugi438_440_decimal_r439')

@lru_cache(None)
def forecasts(period,h,n):
 assert n==439;old.require_gate(n);out={}
 for rule in old.RULES[n]:
  p=old.source(period,h,rule).copy();alpha,L=decimal.confirmation(p,p[f'H437_{rule}'])
  valid=p.source_date.notna();assert p.loc[valid,'source_date'].lt(p.loc[valid,'date']).all()
  cutoff=pd.Timestamp('2019-07-01' if period=='T2019' else '2022-01-01');mask=p.date.le(cutoff).to_numpy();future=p.tp.ge(cutoff).to_numpy()
  altered=p.copy();altered.loc[future,'rv']*=3.
  np.testing.assert_array_equal(alpha[mask],decimal.confirmation(altered,p[f'H437_{rule}'])[0][mask])
  np.testing.assert_array_equal(alpha[mask],decimal.confirmation(p,p[f'H437_{rule}'],~future)[0][mask])
  p[['b1','b2','b3']]=np.repeat(alpha[:,None],3,axis=1);p['B']=alpha*p.B.to_numpy()
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  saved=pd.read_parquet(old.DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('ticker','date','tp','rv','source_date',old.BASE,'x1','x2','x3'):pd.testing.assert_series_equal(p[col],saved[col],check_names=False,check_exact=True)
  for col in ('b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  old.NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_da=float(abs(alpha-saved.b1).max()),max_dB=float(abs(p.B-saved.B).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
  print('PASS Decimal60 personal history',period,h,rule,flush=True)
 return out

def audit():
 old.APPROVED.add(439);old.forecasts=forecasts
 for name in ('CONFIRM_NUMERICS_439.csv','CONFIRM439_INPUT_AUDIT.csv','DEEP_NUMERICAL_439.csv','DEEP_NUMERICAL_440.csv','JOINT_VARIANCE_440.csv'):
  path=old.ROOT/'proverka'/name;target=path.with_name(path.stem+'_INITIAL'+path.suffix)
  if path.exists() and not target.exists():shutil.copyfile(path,target)
 old.audit(439)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--k442r-approved',action='store_true',required=True);args=parser.parse_args();audit()
