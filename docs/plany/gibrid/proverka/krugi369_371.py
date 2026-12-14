"""Independent K372–374 cause-specific discrete publication hazards, strictly censored."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (369,370,371)}
metrics.old.RULES.update(RULES)

def label_source(end):
 return pd.read_parquet(LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','<=',pd.Timestamp(end))])


APPROVED=False
spec=importlib.util.spec_from_file_location('checked279meetings',Path(__file__).with_name('krugi279_281.py'))
meetings=importlib.util.module_from_spec(spec);spec.loader.exec_module(meetings)
spec=importlib.util.spec_from_file_location('checked147calendar',Path(__file__).with_name('krugi147_149.py'))
calendar=importlib.util.module_from_spec(spec);spec.loader.exec_module(calendar)
from functools import lru_cache


def chains(records):
 p=records.copy();p=p.loc[p.code.isin(['MEET','XMET'])&p['isin'].ne('')&p.ref.ne('')&p.ticker.ne('')]
 p['numeric_id']=pd.to_numeric(p.id)
 p=p.sort_values(['time','numeric_id'],kind='stable').drop_duplicates(['isin','ref','known'],keep='last')
 p=p.sort_values(['known','time','numeric_id'],kind='stable')
 return {key:list(group.itertuples(index=False)) for key,group in p.groupby(['isin','ref'],sort=False)}


def included(first,n):return n==369 or (n==370 and first) or (n==371 and not first)


def outcome(previous,next_record):
 #Validity plan>=known applies only to starts, not replacement classification.
 if next_record.status=='plan' and not pd.isna(next_record.plan):
  return 0 if previous.plan==next_record.plan else 1
 return 2


def curve(all_chains,t,n):
 exposure=[];events=[];current={}
 for key,entire in all_chains.items():
  prefix=[r for r in entire if r.known<=t] #No future status, plan or stop inspected.
  if not prefix:continue
  last=prefix[-1]
  if last.status=='plan' and not pd.isna(last.plan) and last.plan>=t:current[key]=(last,len(prefix)==1)
  for i,r in enumerate(prefix):
   if not included(i==0,n) or r.status!='plan' or pd.isna(r.plan) or r.plan<r.known:continue
   limit=min((t-r.known).days,(r.plan-r.known).days)
   next_record=prefix[i+1] if i+1<len(prefix) else None
   if next_record is not None:limit=min(limit,(next_record.known-r.known).days)
   if limit>=1:exposure.append(limit)
   if next_record is not None:
    age=(next_record.known-r.known).days
    if 1<=age<=limit:events.append((age,outcome(r,next_record)))
 maximum=max(exposure,default=0);diff=np.zeros(maximum+2,dtype=np.int64)
 if exposure:
  diff[1]=len(exposure);np.add.at(diff,np.asarray(exposure)+1,-1)
 risk=np.cumsum(diff)[:maximum+1];counts=np.zeros((maximum+1,3),dtype=np.int64)
 for age,k in events:counts[age,k]+=1
 assert (counts.sum(axis=1)<=risk).all()
 rates=np.divide(counts,risk[:,None],out=np.zeros(counts.shape,float),where=risk[:,None]>0)
 no_replace=np.divide(risk-counts.sum(axis=1),risk,out=np.ones(len(risk),float),where=risk>0)
 return rates,no_replace,current


def signal(all_chains,active,t,D,n):
 rates,no_replace,current=curve(all_chains,t,n);result=np.zeros(3)
 for row in active.itertuples(index=False):
  if not (t<D<=row.plan):continue
  r,first=current[(row.isin,row.ref)]
  assert r.known==row.known and str(r.id)==str(row.id) and r.status=='plan' and r.plan==row.plan
  if not included(first,n):continue
  age=(D-r.known).days
  if age>=len(rates):continue
  start=(t-r.known).days+1
  survival=np.prod(no_replace[start:age])
  result+=survival*rates[age]
 return result


@lru_cache(None)
def inputs_meetings():
 assert APPROVED, 'Forecast admission required'
 meetings.APPROVED=True;meetings.require_gate()
 records=meetings.records();records['known']=pd.to_datetime(records.known);records['plan']=pd.to_datetime(records.plan)
 active=meetings.active();assert records.known.le('2026-01-01').all()
 return chains(records),active


@lru_cache(None)
def context(t,n):
 data,active=inputs_meetings()
 return curve(data,pd.Timestamp(t),n)


def signal_context(current,rates,no_replace,active,t,D,n):
 out=np.zeros(3)
 for row in active.itertuples(index=False):
  if not (t<D<=row.plan):continue
  r,first=current[(row.isin,row.ref)]
  assert r.known==row.known and str(r.id)==str(row.id) and r.status=='plan' and r.plan==row.plan
  if not included(first,n):continue
  age=(D-r.known).days
  if age>=len(rates):continue
  start=(t-r.known).days+1
  out+=np.prod(no_replace[start:age])*rates[age]
 return out


def projected(base,period,h):
 p=pd.read_parquet(DATA/f'krug_84/H84_A_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','Q','Q_fixed'])
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],p[['ticker','date','tp','rv']],check_exact=True)
 fixed=calendar.target(base.date,h,True).to_numpy();np.testing.assert_array_equal(fixed,p.Q_fixed)
 PF=np.where(base.date.lt('2025-03-01'),fixed,p.Q.to_numpy())
 previous=pd.read_parquet(DATA/f'krug_87/H87_PF_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','PF'])
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],previous[['ticker','date','tp','rv']],check_exact=True)
 np.testing.assert_array_equal(PF,previous.PF)
 return PF


def features(base,PF,n):
 _,active=inputs_meetings();out=np.zeros((len(base),3))
 for date,ix in base.groupby('date',sort=False).indices.items():
  rates,no_replace,current=context(pd.Timestamp(date),n)
  subset=active.loc[active.date.eq(date)]
  for ticker in base.iloc[ix].ticker.unique():
   rows=ix[base.iloc[ix].ticker.to_numpy()==ticker];assert len(rows)==1
   i=rows[0];D=pd.Timestamp(PF[i])+pd.Timedelta(days=1)
   out[i]=signal_context(current,rates,no_replace,subset.loc[subset.ticker.eq(ticker)],pd.Timestamp(date),D,n)
 return out


spec=importlib.util.spec_from_file_location('checked165slopes',Path(__file__).with_name('krugi165_167.py'))
slopes=importlib.util.module_from_spec(spec);spec.loader.exec_module(slopes)


def forecast(p,W):
 W=np.asarray(W,float)
 return p.C*(p.M*(W*p.f_harj+(1-W)*p.L)+p.D)

def forecasts(period,h,n):
 base=old.frozen(period,h).copy();out={}
 frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14);base[col]=frozen[col].to_numpy()
 PF=projected(base,period,h);x=features(base,PF,n);fit=base.copy();fit['F']=base[BASE]
 for rule in RULES[n]:
  p=base.copy();p[['x1','x2','x3']]=x
  p['B'],beta=slopes.regression(fit,x,int(rule[1:]));p[['b1','b2','b3']]=beta
  p[f'H{n}_{rule}']=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  empty=np.all(x==0,axis=1);p.loc[empty,f'H{n}_{rule}']=p.loc[empty,BASE]
  out[rule]=p
 return out


def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv');assert len(stored)==9
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22'];row=stored.loc[stored.h.eq(h)]
  assert row.channel.tolist()==['x1','x2','x3']
  x=p[['x1','x2','x3']].to_numpy();b=p[['b1','b2','b3']].to_numpy()
  np.testing.assert_allclose(row.mean_x.to_numpy(),np.abs(x).mean(axis=0),rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(row.mean_abs.to_numpy(),np.abs(x*b).mean(axis=0),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'all3h mean(abs(x))/mean(abs(x*b)) before clipping',flush=True)


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--approved',action='store_true');args=p.parse_args();APPROVED=args.approved;assert APPROVED
 for n in args.n or RULES:
  assert (ROOT/f'krug_{n}/REZ.csv').exists(),'No evaluation before published REZ'
  audit(n,not args.no_benchmarks);channels(n)
