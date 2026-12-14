"""Independent K279–281 meeting-plan features; real reads require ACTIVE PASS."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked270',Path(__file__).with_name('krugi270_272.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
stream=old.stream;metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (276,277,278)}
metrics.old.RULES.update(RULES)
APPROVED=False

def require_pass(report):
 assert report['status']=='PASS','ACTIVE has no independent PASS'
 assert report['date_start']=='2014-01-01' and report['date_end']=='2026-02-03'
 assert report['exact_timestamp_conflicts']==0

@lru_cache(None)
def active():
 assert APPROVED,'Real audit must wait for parent notice and --active-approved'
 report=json.loads((ROOT/'proverka/meetings_ACTIVE_CHECK.json').read_text());require_pass(report)
 for source in report['source_sha256']:
  path=ROOT.parents[2]/source['path']
  assert hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256']
 path=ROOT/'proverka/meetings_ACTIVE_INDEPENDENT.csv'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==report['sha256']
 own=pd.read_csv(path,dtype=str,keep_default_na=False)
 stored=pd.read_csv(ROOT/'meetings/ACTIVE.csv',dtype=str,keep_default_na=False)
 fields=['date','ticker','plan','isin','ref','code','id','known']
 pd.testing.assert_frame_equal(own[fields],stored[fields],check_exact=True)
 assert len(own)==report['calendar_rows'] and not own.duplicated(['date','ticker','plan']).any()
 for col in ('date','plan','known'):own[col]=pd.to_datetime(own[col])
 for col in ('date','plan','known'):assert pd.api.types.is_datetime64_ns_dtype(own[col]) and own[col].notna().all()
 assert own.known.le(own.date).all() and own.date.le(own.plan).all()
 assert own.date.le('2026-02-03').all() and own.code.isin(['MEET','XMET']).all()
 print('PASS ACTIVE',len(own),'rows,',len(own)*len(fields),'fields; date/plan/known datetime64[ns]; hashes and exact table verified',flush=True)
 return own

def features(rows,PF,plans,versions,n):
 query=rows[['ticker','date']].copy();query['row']=np.arange(len(query));query['PF']=PF
 selected=query.merge(plans[['ticker','date','plan','known']],on=['ticker','date'],how='inner',validate='many_to_many')
 x=np.zeros((len(rows),3))
 if selected.empty:return x
 assert selected.known.le(selected.date).all() and selected.date.le(selected.plan).all()
 center=np.busday_offset(selected.plan.to_numpy().astype('datetime64[D]'),0,roll='forward')
 days=[np.busday_offset(center,-1,roll='forward'),center,np.busday_offset(center,1,roll='forward')]
 if n==276:value=np.exp2(-(selected.date-selected.known).dt.days.to_numpy()/7)
 elif n==277:value=np.minimum(1,(selected.plan-selected.known).dt.days.to_numpy()/30)
 elif n==278:
  value=np.zeros(len(selected))
  for ev in versions.itertuples():
   mask=selected.ticker.eq(ev.ticker)&selected.date.ge(ev.known)&selected.date.lt(ev.stop)&selected.plan.le(ev.record)&(selected.plan+pd.Timedelta(days=31)).ge(ev.record)
   value[mask.to_numpy()]=1.
 else:raise ValueError(n)
 for col,date in enumerate(days):
  match=selected.PF.to_numpy().astype('datetime64[D]')==date
  np.maximum.at(x[:,col],selected.row.to_numpy(),np.where(match,value,0.))
 return x

@lru_cache(None)
def design(period,h,n):
 plans=active()
 base=stream.old.frozen(period,h)
 versions=stream.dvca.events(period) if n==278 else None
 return features(base,old.projection(period,h),plans,versions,n)

def forecasts(period,h,n):
 active()
 base=stream.old.frozen(period,h);x=design(period,h,n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  new=stream.old.old.old.forecast(p,B).to_numpy()
  p[f'H{n}_{rule}']=np.where(np.all(x==0,axis=1),base[BASE].to_numpy(),new);out[rule]=p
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
 APPROVED=args.active_approved
 active();stream.inventory()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
