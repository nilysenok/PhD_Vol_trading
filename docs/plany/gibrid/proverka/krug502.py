"""Independent K505: unconditional N/I/S means and separate frequency/severity.
No primary new implementation imported. Real reads are behind explicit root gate.
"""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib,json
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base_source=load('krugi411_413');jump_source=load('krugi315_317');activity=load('krugi141_143')
metrics,core,ROOT,DATA,BASE=base_source.metrics,base_source.core,base_source.ROOT,base_source.DATA,base_source.BASE
RULES={502:('P5','P22','P63')};metrics.old.RULES.update(RULES)
APPROVED=False;MANIFEST=[];NUMERICAL=[]

def gate():assert APPROVED and (ROOT/'krug_502/REZ.csv').is_file() and (ROOT/'deep_502/CHANNELS.csv').is_file(),'Wait root readiness'

def prefix(table,dates):
 if table.empty:return np.zeros((len(dates),2))
 p=table.groupby('tp')[['s','c']].sum().cumsum();pos=p.index.searchsorted(pd.DatetimeIndex(dates),side='left')
 return np.concatenate([np.zeros((1,2)),p.to_numpy()],axis=0)[pos]

def mean3(history,y,hgroup,query,qgroup,prior,mask=None):
 valid=np.ones(len(history),bool) if mask is None else np.asarray(mask,bool)
 t=pd.DataFrame(dict(ticker=history.ticker.to_numpy()[valid],tp=history.tp.to_numpy()[valid],g=np.asarray(hgroup)[valid],s=np.asarray(y,float)[valid],c=np.ones(valid.sum())))
 total=prefix(t,query.date);global_level=(total[:,0]+17*prior)/(total[:,1]+17);out=np.empty(len(query))
 for group in np.unique(qgroup):
  ix=np.flatnonzero(qgroup==group);group_table=t.loc[t.g.eq(group)];values=prefix(group_table,query.iloc[ix].date)
  pooled=(values[:,0]+17*global_level[ix])/(values[:,1]+17)
  for ticker in query.iloc[ix].ticker.unique():
   loc=np.flatnonzero(query.iloc[ix].ticker.to_numpy()==ticker);rows=ix[loc];values=prefix(group_table.loc[group_table.ticker.eq(ticker)],query.iloc[rows].date)
   out[rows]=(values[:,0]+17*pooled[loc])/(values[:,1]+17)
 assert np.isfinite(out).all() and (out>=0).all()
 return out

def calendar_counts(calendar,query):
 assert not calendar.duplicated(['ticker','date']).any()
 assert calendar.groupby('date').ticker.nunique().eq(17).all()
 count=calendar.groupby('date')[['a','v']].sum();q=query[['date']].join(count,on='date',validate='many_to_one');assert q[['a','v']].notna().all().all()
 return q.a.ge(6).to_numpy(int),q.v.ge(6).to_numpy(int)

def labels(frame,jump):
 jump=np.asarray(jump,float);rv=frame.rv.to_numpy(float);f=frame[BASE].to_numpy(float)
 assert np.isfinite(jump).all() and (jump>=0).all() and (jump<=rv).all() and (f>0).all()
 flags=pd.Series((rv>0)&(jump>=rv/2),index=frame.index)
 common=flags.groupby(frame.tp).transform('sum').ge(6).to_numpy()
 values=np.column_stack([(rv-jump)/f,np.where(common,0,jump/f),np.where(common,jump/f,0)])
 np.testing.assert_allclose(values.sum(axis=1),rv/f,rtol=1e-12,atol=1e-14)
 return values,common

def estimates(history,query,values,rule,hcalendar,qcalendar):
 N,I,S=np.asarray(values).T;zero_h=np.zeros(len(history),int);zero_q=np.zeros(len(query),int)
 ha=history.a.to_numpy(int);hv=history.v.to_numpy(int);qa=query.a.to_numpy(int);qv=query.v.to_numpy(int)
 if rule=='P5':
  out=[mean3(history,N,ha+2*hv,query,qa+2*qv,1),mean3(history,I,zero_h,query,zero_q,0),mean3(history,S,zero_h,query,zero_q,0)]
 elif rule=='P22':
  probability=mean3(history,(I>0).astype(float),ha,query,qa,0);severity=mean3(history,I,hv,query,qv,0,I>0)
  out=[mean3(history,N,zero_h,query,zero_q,1),probability*severity,mean3(history,S,zero_h,query,zero_q,0)]
 elif rule=='P63':
  hA,hV=calendar_counts(hcalendar,history);qA,qV=calendar_counts(qcalendar,query)
  probability=mean3(history,(S>0).astype(float),hA,query,qA,0);severity=mean3(history,S,hV,query,qV,0,S>0)
  out=[mean3(history,N,zero_h,query,zero_q,1),mean3(history,I,zero_h,query,zero_q,0),probability*severity]
 else:raise ValueError(rule)
 x=np.column_stack(out);assert (x.sum(axis=1)>0).all();return x

def prediction(frame,x):
 R=frame.C*frame.M*(frame.w*frame.f_harj+(1-frame.w)*frame.L);A=frame.C*frame.D
 return A+R*x.sum(axis=1)

@lru_cache(None)
def feature_calendar(period,dates_tuple):
 gate();dates=pd.DatetimeIndex(dates_tuple);universe=activity.bars.TICKERS
 keys=pd.MultiIndex.from_product([universe,dates],names=['ticker','date']).to_frame(index=False)
 raw=activity.bars.states.source(activity.ENDS[period]);s=activity.bars.states.design(raw,keys)
 a=(s.jump_share.ge(.5)&s.observed.lt(s.date)).to_numpy(int)
 z=activity.centered(activity.indicators(period)[141],22)
 v=z.reindex(pd.MultiIndex.from_frame(keys)).fillna(0.).ge(np.log(2)).to_numpy(int)
 out=keys.assign(a=a,v=v);assert out.groupby('date').ticker.nunique().eq(17).all()
 MANIFEST.append(dict(period=period,kind='all17_calendar',rows=len(out),sha256=hashlib.sha256(pd.util.hash_pandas_object(out,index=False).to_numpy().tobytes()).hexdigest()))
 return out

@lru_cache(None)
def inputs(period,h):
 gate();base=base_source.stream(period,h).copy();end=max(base.date.max(),base.tp.max());assert end<=pd.Timestamp('2026-02-03')
 raw=jump_source.label_source(end);linked=base[['ticker','tp','rv']].merge(raw.rename(columns={'date':'tp','rv':'raw_rv'}),on=['ticker','tp'],how='left',validate='one_to_one')
 np.testing.assert_allclose(linked.rv,linked.raw_rv,rtol=1e-12,atol=1e-14)
 calendar=feature_calendar(period,tuple(sorted(base.date.unique())))
 base=base.merge(calendar,on=['ticker','date'],how='left',validate='one_to_one');assert base[['a','v']].notna().all().all()
 np.testing.assert_array_equal(base.a.to_numpy(int),base.state.to_numpy(int)&1);np.testing.assert_array_equal(base.v.to_numpy(int),(base.state.to_numpy(int)&2)//2)
 y,common=labels(base,linked.jump.to_numpy());base['common']=common
 MANIFEST.append(dict(period=period,h=h,kind='target_labels',rows=len(base),max_tp=str(end),sha256=hashlib.sha256(pd.util.hash_pandas_object(linked,index=False).to_numpy().tobytes()).hexdigest()))
 return base,y,calendar

@lru_cache(None)
def forecasts(period,h,n=502):
 gate();assert n==502;base,y,calendar=inputs(period,h);out={}
 for rule in RULES[n]:
  p=base.copy();x=estimates(base,base,y,rule,calendar,calendar);p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=1.;p['B']=np.log(x.sum(axis=1));name=f'H502_{rule}';p[name]=prediction(base,x)
  stored=pd.read_parquet(DATA/f'krug_502/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],stored[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(period=period,h=h,rule=rule,rows=len(p),max_x=float(abs(x-stored[['x1','x2','x3']].to_numpy()).max()),max_prediction=float(abs(p[name]-stored[name]).max())))
  out[rule]=p
 return out

def channels():
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/'deep_502/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print('502 CHANNELS PASS',flush=True)

def audit():
 gate();metrics.audit(502,predict=forecasts,rules=RULES[502],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[502]=RULES[502];core.binding.retained_baseline(502);metrics.old.rmse_comparison(502)
 for rule in RULES[502]:metrics.old.benchmark_tables(502,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUT_502_INDEPENDENT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_502_INDEPENDENT.csv',index=False)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--root-approved',action='store_true');q.add_argument('--forecasts-only',action='store_true');args=q.parse_args();APPROVED=args.root_approved
 if args.forecasts_only:
  for h in (1,5,22):
   for period in ('full','T2019','extended'):
    forecasts(period,h);print('502 forecasts PASS',period,h,flush=True)
  channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUT_502_INDEPENDENT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_502_INDEPENDENT.csv',index=False)
 else:audit()
