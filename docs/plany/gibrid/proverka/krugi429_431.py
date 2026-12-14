"""Independent K432–434: version-content hazards of past disclosed DVCA."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import json
import re
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi369_371');slopes=load('krugi165_167')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (429,430,431)};metrics.old.RULES.update(RULES)
APPROVED=False;COVERAGE=[]
MONTHS={v:i+1 for i,v in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split())}

def versions(raw):
 p=raw.rename(columns={'news_id':'id','ca_reference':'ref','publication_at_msk':'time','known_from_date_conservative':'known','record_date':'record','is_ca_cancelled_by_this_notice':'cancel'}).copy()
 p['time']=pd.to_datetime(p.time);p['known']=pd.to_datetime(p.known);p['record']=pd.to_datetime(p.record)
 assert p.known.eq(p.time.dt.normalize()+pd.Timedelta(days=1)).all() and p.time.lt('2026-01-01').all()
 assert p.cancel.isin(['True','False']).all() and p.ref.ne('').all()
 p['amount']=pd.to_numeric(p.dps,errors='raise')*np.where(p.ticker.eq('VTBR')&p.time.lt('2024-07-15'),5000.,1.)
 consistency=p.groupby(['isin','ref','time'])[['amount','currency','cancel','record']].nunique(dropna=False);assert not consistency.gt(1).any(axis=None)
 p=p.sort_values(['time','id'],kind='stable').drop_duplicates(['isin','ref','known'],keep='last')
 p['cash']=p.amount.where(p.cancel.eq('False')&p.amount.gt(0)&p.currency.eq('RUB')&p.record.notna(),0.)
 p['J']=p.cash.gt(0).astype(int);p['cancel']=p.cancel.eq('True')
 return {key:list(g.sort_values(['known','time','id']).itertuples(index=False)) for key,g in p.groupby(['isin','ref'],sort=False)}


def same(a,b):return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and a==b)


def outcome(previous,next_):
 if next_.cancel:return 0
 if not all(same(getattr(previous,col),getattr(next_,col)) for col in ('amount','currency','record')):return 1
 return 2


def census(chains,t,universe):
 t=min(pd.Timestamp(t),pd.Timestamp('2026-01-01'));active=[];exposure=[];events=[];maximum=0
 for chain in chains.values():
  prefix=[r for r in chain if r.known<=t]
  if not prefix:continue
  last=prefix[-1]
  if not last.cancel and (pd.isna(last.record) or last.record>=t):active.append(last)
  for i,r in enumerate(prefix):
   if r.cancel:continue
   limit=(t-r.known).days-2
   if pd.notna(r.record):limit=min(limit,(r.record-r.known).days)
   next_=prefix[i+1] if i+1<len(prefix) else None
   if next_ is not None:limit=min(limit,(next_.known-r.known).days-1)
   if limit<0:continue
   stock=universe.index(r.ticker);exposure.append((stock,r.J,limit));maximum=max(maximum,limit)
   if next_ is not None:
    age=(next_.known-r.known).days-1
    if 0<=age<=limit:events.append((stock,r.J,age,outcome(r,next_)))
 diff=np.zeros((17,2,maximum+2),dtype=np.int64);counts=np.zeros((17,2,maximum+1,3),dtype=np.int64)
 for stock,J,limit in exposure:diff[stock,J,0]+=1;diff[stock,J,limit+1]-=1
 risk=np.cumsum(diff,axis=2)[:,:,:maximum+1]
 for stock,J,age,code in events:counts[stock,J,age,code]+=1
 assert (counts.sum(axis=3)<=risk).all()
 global_risk=risk.sum(axis=(0,1));global_counts=counts.sum(axis=(0,1));base=global_counts/(global_risk[:,None]+1)
 J_risk=risk.sum(axis=0);J_counts=counts.sum(axis=0);by_J=(J_counts+base[None,:,:])/(J_risk[:,:,None]+1)
 by_stock=(counts+17*by_J[None,:,:,:])/(risk[:,:,:,None]+17)
 return active,(base,by_J,by_stock)


def signal(active,rates,ticker,t,PF,n,universe):
 t=pd.Timestamp(t);PF=pd.Timestamp(PF);out=np.zeros(3)
 if t>=pd.Timestamp('2026-01-01') or PF<=t:return out
 base,by_J,by_stock=rates
 for r in active:
  if r.ticker!=ticker or (pd.notna(r.record) and PF-pd.Timedelta(days=1)>r.record):continue
  freq=base if n==429 else by_J[r.J] if n==430 else by_stock[universe.index(ticker),r.J]
  start=(t-r.known).days;end=(PF-r.known).days-1
  if end<0 or end>=len(freq):continue
  survival=np.prod(1-freq[start:end].sum(axis=1));out+=survival*freq[end]
 return out


@lru_cache(None)
def source():
 assert APPROVED
 paths=[ROOT/'proverka/region_DVCA_2016_2021.csv']+[ROOT/f'proverka/region_DVCA_{y}_{y}.csv' for y in range(2022,2026)]
 raw=pd.concat([pd.read_csv(path,dtype=str,keep_default_na=False) for path in paths],ignore_index=True);assert raw.year.astype(int).between(2016,2025).all()
 manifest={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
 (ROOT/'proverka/DVCA429_431_INPUT_SHA.json').write_text(json.dumps(manifest,indent=2)+'\n')
 return versions(raw)


@lru_cache(None)
def forecasts(period,h,n):
 assert APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file()
 base=old.old.frozen(period,h).copy();frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14);base[col]=frozen[col].to_numpy()
 PF=old.projected(base,period,h);x=np.zeros((len(base),3))
 universe=sorted(base.ticker.unique());assert len(universe)==17
 chains=source()
 for date,ix in base.groupby('date',sort=False).indices.items():
  active,rates=census(chains,date,universe)
  for i in ix:x[i]=signal(active,rates,base.ticker.iloc[i],date,PF[i],n,universe)
 assert np.isfinite(x).all() and (x>=0).all()
 fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();p['PF']=PF;p[['x1','x2','x3']]=x
  p['B'],beta=slopes.regression(fit,x,int(rule[1:]));p[['b1','b2','b3']]=beta
  p[f'H{n}_{rule}']=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  empty=np.all(x==0,axis=1);p.loc[empty,f'H{n}_{rule}']=p.loc[empty,BASE]
  out[rule]=p
 return out

def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv');assert len(stored)==9
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22'];row=stored.loc[stored.h.eq(h)];assert row.channel.tolist()==['x1','x2','x3']
  np.testing.assert_allclose(row.mean_x,np.abs(p[['x1','x2','x3']]).mean(axis=0),rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(row.mean_abs,np.abs(p[['x1','x2','x3']].to_numpy()*p[['b1','b2','b3']].to_numpy()).mean(axis=0),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,flush=True)

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=tuple(RULES));p.add_argument('--approved',action='store_true');p.add_argument('--no-benchmarks',action='store_true');a=p.parse_args();APPROVED=a.approved;assert APPROVED
 for n in a.n or RULES:audit(n,not a.no_benchmarks)
