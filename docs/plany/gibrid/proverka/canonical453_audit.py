"""Separately authorized algorithm audit453 on independently verified frozen x.
Does not replace the primary end-to-end failure or the Decimal adjudication.
"""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked453',Path(__file__).with_name('krugi453_455.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
CHECKED=[]

@lru_cache(None)
def forecasts(period,h,n):
 assert n==453;a.require_gate(n);base=a.source.stream(period,h);x,date=a.source.old.features(base,a.history(period,n),h)
 first=pd.read_parquet(a.DATA/f'krug_453/H453_P5_{period}_h{h}.parquet');xx=first[['x1','x2','x3']].to_numpy()
 np.testing.assert_allclose(x,xx,rtol=1e-12,atol=1e-14);pd.testing.assert_series_equal(pd.Series(date),first.source_date.reset_index(drop=True),check_names=False,check_exact=True)
 CHECKED.append(dict(period=period,h=h,rows=len(base),max_dx=float(abs(x-xx).max())))
 fit=base.copy();fit['F']=base[a.BASE];out={}
 for rule in a.RULES[n]:
  p=base.copy();B,beta=a.source.slopes.regression(fit,xx,int(rule[1:]));p[['x1','x2','x3']]=xx;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(a.DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3'):np.testing.assert_array_equal(p[col],saved[col])
  for col in ('b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  a.NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-xx).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def audit():
 a.APPROVED.add(453);a.forecasts=forecasts;a.audit(453)
 pd.DataFrame(CHECKED).to_csv(a.ROOT/'proverka/CANONICAL453_VERIFIED_X.csv',index=False)
if __name__=='__main__':audit()
