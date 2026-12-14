"""Independent K453–455 conditional annual first-message calendar risk."""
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
RULES={n:('P5','P22','P63') for n in (450,451,452)};metrics.old.RULES.update(RULES)
APPROVED=False;COVERAGE=[]
MONTHS={v:i+1 for i,v in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split())}

meetings=load('krugi279_281');dvca=load('krugi429_431')
START=(2015,2015,2017)


def phase(day):
 day=pd.Timestamp(day);return pd.Timestamp(year=2000,month=day.month,day=day.day).dayofyear


def first_in_year(events):
 p=events.copy();p['year']=p.known.dt.year
 p=p.sort_values('known').drop_duplicates(['ticker','kind','year'],keep='first')
 return {(int(r.kind),r.ticker,int(r.year)):phase(r.known) for r in p.itertuples(index=False)}


def seasonal(annual,t,PF,n,universe):
 t=pd.Timestamp(t);PF=pd.Timestamp(PF);out=np.zeros((len(universe),3))
 if t.year>=2026 or PF.year!=t.year:return out
 now=phase(t);center=phase(PF)
 for kind,start in enumerate(START):
  N=np.zeros(len(universe));M=np.zeros(len(universe))
  for i,ticker in enumerate(universe):
   for year in range(start,min(t.year,2026)):
    first=annual.get((kind,ticker,year))
    if first is None or first>now:
     N[i]+=1
     if first is not None and abs(first-center)<=6:M[i]+=1-abs(first-center)/7
  if n==450:out[:,kind]=M.sum()/(N.sum()+1)
  elif n==451:out[:,kind]=M/(N+1)
  else:
   assert n==452;out[:,kind]=(M+(M.sum()-M)/(N.sum()-N+1))/(N+1)
  for i,ticker in enumerate(universe):
   current=annual.get((kind,ticker,t.year))
   if current is not None and current<=now:out[i,kind]=0.
 return out


@lru_cache(None)
def source():
 assert APPROVED
 meetings.APPROVED=True;records=meetings.records();plans=meetings.news_events(records,279)
 plan_events=plans[['ticker','known','code']].copy();plan_events['kind']=plan_events.code.map({'MEET':0,'XMET':1})
 paths=[ROOT/'proverka/region_DVCA_2016_2021.csv']+[ROOT/f'proverka/region_DVCA_{y}_{y}.csv' for y in range(2022,2026)]
 raw=pd.concat([pd.read_csv(path,dtype=str,keep_default_na=False) for path in paths],ignore_index=True);assert raw.year.astype(int).between(2016,2025).all()
 chains=dvca.versions(raw);cash_events=pd.DataFrame([dict(ticker=chain[0].ticker,known=chain[0].known,kind=2) for chain in chains.values()])
 events=pd.concat([plan_events[['ticker','known','kind']],cash_events],ignore_index=True);assert events.known.le('2026-01-01').all()
 manifest={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths};manifest['meetings_gate_sha256']=hashlib.sha256((ROOT/'proverka/meetings_ACTIVE_CHECK.json').read_bytes()).hexdigest()
 (ROOT/'proverka/SOURCES450_452_SHA.json').write_text(json.dumps(manifest,indent=2)+'\n')
 return first_in_year(events)


@lru_cache(None)
def forecasts(period,h,n):
 assert APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file()
 base=old.old.frozen(period,h).copy();frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14);base[col]=frozen[col].to_numpy()
 PF=old.projected(base,period,h);x=np.zeros((len(base),3))
 universe=sorted(base.ticker.unique());assert len(universe)==17
 annual=source()
 for date,ix in base.groupby('date',sort=False).indices.items():
  for projected in np.unique(PF[ix]):
   rows=ix[PF[ix]==projected];table=seasonal(annual,date,projected,n,universe)
   x[rows]=table[[universe.index(ticker) for ticker in base.iloc[rows].ticker]]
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
