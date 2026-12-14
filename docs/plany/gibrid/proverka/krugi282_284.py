"""Independent K285–287 active meeting-plan windows and publication stage."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked276',Path(__file__).with_name('krugi276_278.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
stream,metrics,core,ROOT,DATA,BASE=old.stream,old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (282,283,284)}
metrics.old.RULES.update(RULES)

def features(rows,PF,plans,n):
 query=rows[['ticker','date']].copy();query['row']=np.arange(len(query));query['PF']=PF
 selected=query.merge(plans[['ticker','date','plan','known']],on=['ticker','date'],how='inner',validate='many_to_many')
 x=np.zeros((len(rows),3))
 if selected.empty:return x
 assert selected.known.le(selected.date).all() and selected.date.le(selected.plan).all()
 delta=(selected.plan-selected.PF).dt.days.to_numpy()
 if n in (282,283):
  if n==283:delta=-delta
  masks=[(delta>=lo)&(delta<=hi) for lo,hi in [(1,3),(4,10),(11,21)]]
 elif n==284:
  length=(selected.plan-selected.known).dt.days.to_numpy()
  numerator=(selected.PF-selected.known).dt.days.to_numpy()
  valid=selected.known.le(selected.PF).to_numpy()&selected.PF.le(selected.plan).to_numpy()
  fraction=np.divide(numerator,length,out=np.ones(len(selected)),where=length!=0)
  masks=[valid&(fraction>=0)&(fraction<1/3),valid&(fraction>=1/3)&(fraction<2/3),valid&(fraction>=2/3)&(fraction<=1)]
 else:raise ValueError(n)
 for col,mask in enumerate(masks):np.maximum.at(x[:,col],selected.row.to_numpy(),mask.astype(float))
 return x

@lru_cache(None)
def design(period,h,n):
 plans=old.active();base=stream.old.frozen(period,h)
 return features(base,old.old.projection(period,h),plans,n)

def forecasts(period,h,n):
 old.active();base=stream.old.frozen(period,h);x=design(period,h,n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  adjusted=stream.old.old.old.forecast(p,B).to_numpy()
  p[f'H{n}_{rule}']=np.where(np.all(x==0,axis=1),base[BASE].to_numpy(),adjusted);out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--active-approved',action='store_true');args=p.parse_args()
 old.APPROVED=args.active_approved;old.active();stream.inventory()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
