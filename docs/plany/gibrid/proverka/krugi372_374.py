"""Independent K375–377 independent meeting risk through leave-own-out jump network."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi318_320');meetings=load('krugi273_275')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (372,373,374)}
metrics.old.RULES.update(RULES);APPROVED=False;MANIFEST=[];NUMERICAL=[]

def require_gate(n):
 assert APPROVED,'Real audit waits for REZ admission and --run-admitted'
 assert (ROOT/f'krug_{n}/REZ.csv').exists(),'No published results for this round'
 meetings.APPROVED=True;meetings.require_gate()

def flags_for_pair(origin,PF,plans,universe=old.UNIVERSE):
 flags=np.zeros((len(universe),3))
 for row in plans.loc[plans.date.eq(origin)].itertuples():
  assert row.known<=origin<=row.plan
  center=row.plan
  while center.weekday()>4:center+=pd.Timedelta(days=1)
  previous=center-pd.Timedelta(days=1)
  while previous.weekday()>4:previous-=pd.Timedelta(days=1)
  following=center+pd.Timedelta(days=1)
  while following.weekday()>4:following+=pd.Timedelta(days=1)
  if row.ticker in universe:
   i=universe.index(row.ticker);flags[i]=np.maximum(flags[i],[PF==v for v in (previous,center,following)])
 return flags

def weights_from_labels(table,n):
 j=table.to_numpy(dtype=np.int64);out=np.zeros((len(j),len(table.columns),len(table.columns)))
 assert n in (373,374)
 for position in range(len(j)):
  numerator,denominator=old.window(j,position,int(n==374))
  out[position]=numerator/denominator
 return out

def features(query,PF,plans,n,dates=None,weights=None,universe=old.UNIVERSE):
 assert len(query)==len(PF);out=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 if n==372:
  fixed=np.ones((len(universe),len(universe)));np.fill_diagonal(fixed,0.)
 else:
  assert n in (373,374) and dates is not None and weights is not None
 cache={}
 for i,row in enumerate(query.itertuples()):
  key=(row.date,pd.Timestamp(PF[i]))
  if key not in cache:cache[key]=flags_for_pair(*key,plans,universe)
  own=universe.index(row.ticker)
  if n==372:w=fixed[own]
  else:
   position=dates.searchsorted(row.date,side='left')-1
   if position<0:continue
   observed[i]=dates[position].to_datetime64();w=weights[position,own]
  assert w[own]==0
  total=w.sum()
  if total>0:out[i]=w@cache[key]/total
 good=~pd.isna(observed);assert (observed[good]<query.date.to_numpy()[good]).all()
 return out,observed

@lru_cache(None)
def network(period,n):
 raw=old.old.label_source(old.ENDS[period]);assert raw.date.le(old.ENDS[period]).all()
 table=old.complete(raw)
 return table.index,weights_from_labels(table,n)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.frozen(period,h);PF=meetings.meeting_projection(period,h)
 dates,weights=(None,None) if n==372 else network(period,n)
 x,date=features(base,PF,meetings.active(),n,dates,weights);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date;p['PF']=PF
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  if 'PF' in saved:np.testing.assert_array_equal(PF,saved.PF.to_numpy())
  if 'source_date' in saved:pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for j in (1,2,3):
   sx=saved[f'x{j}'].to_numpy();sb=saved[f'b{j}'].to_numpy()
   NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,channel=f'x{j}',max_dx=float(abs(x[:,j-1]-sx).max()),max_db=float(abs(beta[:,j-1]-sb).max()),mean_abs_x=float(abs(x[:,j-1]).mean()),mean_abs_xb=float(abs(x[:,j-1]*beta[:,j-1]).mean()),zero_pattern_diff=int(((x[:,j-1]==0)!=(sx==0)).sum()),opposite_sign=int(((x[:,j-1]*sx)<0).sum())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS all horizons: mean|x| and mean|x*b| before clip PASS',flush=True)
 print(own.to_string(),flush=True)

def audit(n,benchmarks=True):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n)
 pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/MEETING_NETWORK_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES);p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--run-admitted',action='store_true');args=p.parse_args()
 APPROVED=args.run_admitted
 for n in args.n or [372]:audit(n,not args.no_benchmarks)
