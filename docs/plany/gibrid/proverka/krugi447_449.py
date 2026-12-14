"""Independent K450–452 seasonal publication intensities; no new model imported."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
source=load('krugi411_413');meetings=load('krugi279_281');public=load('krugi270_272')
metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES={n:('P5','P22','P63') for n in (447,448,449)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def phase(dates):
 dates=pd.DatetimeIndex(dates);return np.array([pd.Timestamp(year=2000,month=d.month,day=d.day).dayofyear-1 for d in dates])

def first_dvca(raw):
 p=raw.copy();p['time']=pd.to_datetime(p.publication_at_msk);p['known']=pd.to_datetime(p.known_from_date_conservative)
 assert p.known.eq(p.time.dt.normalize()+pd.Timedelta(days=1)).all()
 p=p.rename(columns={'ca_reference':'ref','news_id':'id'})
 assert p.ref.astype(str).str.len().gt(0).all()
 p=p.sort_values(['time','id'],kind='stable').drop_duplicates(['isin','ref','known'],keep='last')
 return p.groupby(['isin','ref'],sort=False).head(1)[['ticker','known']].copy()

def seasonal(query,PF,streams,n):
 assert n in (447,448,449) and len(query)==len(PF);out=np.zeros((len(query),3));target=phase(PF)
 for j,(events,start) in enumerate(zip(streams,(2015,2015,2017))):
  events=events.copy();events['year']=pd.to_datetime(events.known).dt.year;events['phase']=phase(events.known)
  for year,ix in query.groupby(query.date.dt.year,sort=False).indices.items():
   stop=min(int(year)-1,2025);years=max(0,stop-start+1)
   if not years:continue
   past=events.loc[events.year.between(start,stop)]
   if past.empty:continue
   for pf in np.unique(target[ix]):
    rows=ix[target[ix]==pf];distance=np.abs(past.phase.to_numpy()-pf);distance=np.minimum(distance,366-distance);w=np.maximum(0.,1-distance/7.)
    pooled=float(np.sum(w))/(17*years)
    if n==447:out[rows,j]=pooled;continue
    sums=pd.Series(w,index=past.ticker).groupby(level=0).sum();own=query.iloc[rows].ticker.map(sums).fillna(0.).to_numpy()
    out[rows,j]=own/years if n==448 else (own+pooled)/(years+1)
 return out

@lru_cache(None)
def events(period):
 meetings.APPROVED=True;raw=meetings.records();end=pd.Timestamp({'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]);raw=raw.loc[raw.known.le(end)]
 first=meetings.news_events(raw,279);streams=[first.loc[first.code.eq(code),['ticker','known']].copy() for code in ('MEET','XMET')]
 paths=[ROOT/'proverka/region_DVCA_2016_2021.csv']+[ROOT/f'proverka/region_DVCA_{y}_{y}.csv' for y in range(2022,2026)]
 parts=[]
 for path in paths:
  p=pd.read_csv(path,dtype=str,keep_default_na=False);p=p.loc[pd.to_datetime(p.known_from_date_conservative).le(end)].copy();parts.append(p)
  MANIFEST.append(dict(period=period,source=path.name,rows=len(p),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()))
 streams.append(first_dvca(pd.concat(parts,ignore_index=True)))
 for j,p in enumerate(streams):
  assert p.ticker.isin(source.old.bars.TICKERS).all() and p.known.le(end).all()
  MANIFEST.append(dict(period=period,source=f'first_stream_{j+1}',rows=len(p),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()))
 return tuple(streams)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);PF=public.projection(period,h);x=seasonal(base,PF,events(period),n);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]));p['PF']=PF;p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),rows=len(p)))
  out[rule]=p
 return out

def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,stored.index);np.testing.assert_allclose(own.to_numpy(),stored[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/SEASONS{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/SEASON_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
