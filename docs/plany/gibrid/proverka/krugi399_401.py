"""Independent K402–404: own active publication text only, no later versions."""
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
RULES={n:('P5','P22','P63') for n in (399,400,401)};metrics.old.RULES.update(RULES)
APPROVED=False;COVERAGE=[]
MONTHS={v:i+1 for i,v in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split())}

def record_date(value):
 value=' '.join(str(value).split()).lower()
 if not value:return pd.NaT
 match=re.fullmatch(r'(\d{1,2})\s+('+'|'.join(MONTHS)+r')\s+(20\d{2})\s*г\s*\.?',value)
 if match:return pd.Timestamp(year=int(match[3]),month=MONTHS[match[2]],day=int(match[1]))
 match=re.fullmatch(r'(\d{2})\.(\d{2})\.(20\d{2})',value)
 if match:return pd.Timestamp(year=int(match[3]),month=int(match[2]),day=int(match[1]))
 raise AssertionError(('Unrecognised literal record date',value))

def form(value):
 assert value in ('Очная','Заочная',''),('Unknown exact meeting form',value)
 return {'Очная':0,'Заочная':1,'':2}[value]

def one_message(row,PF,n):
 out=np.zeros(3)
 if n==400:
  if pd.notna(row.record):
   delta=(pd.Timestamp(PF)-row.record).days
   if delta in (-1,0,1):out[delta+1]=1.
 elif abs((pd.Timestamp(PF)-row.plan).days)<=1:
  if n==399:out[form(row.meeting_form)]=1.
  else:
   assert n==401
   out[:]=[row.повест,row.дивиденд,max(row.выкуп,row.капитал,row.реорганиз)]
 return out

def signal(active,table,ticker,t,PF,n):
 subset=active.loc[active.date.eq(t)&active.ticker.eq(ticker)]
 out=np.zeros(3)
 for row in subset.itertuples(index=False):
  assert row.known<=t
  text=table.loc[str(row.id)]
  joined=type('Message',(),dict(plan=row.plan,record=text.record,meeting_form=text.meeting_form,**{s:int(text[s]) for s in ('повест','дивиденд','выкуп','капитал','реорганиз')}))
  out=np.maximum(out,one_message(joined,PF,n))
 return out

@lru_cache(None)
def text_inputs():
 assert APPROVED,'Wait for independently admitted TEXT_PLAN_AUDIT'
 gate=json.loads((ROOT/'proverka/CARD_399_401_CHECK.json').read_text())
 for relative,digest in gate['files'].items():assert hashlib.sha256((ROOT.parents[2]/relative).read_bytes()).hexdigest()==digest
 manifest=pd.read_csv(ROOT/'proverka/TEXT_PLAN_AUDIT_MANIFEST.csv',dtype=str)
 for row in manifest.itertuples(index=False):assert hashlib.sha256((ROOT.parents[2]/row.path).read_bytes()).hexdigest()==row.sha256
 old.APPROVED=True;_,active=old.inputs_meetings()
 table=pd.read_csv(ROOT/'proverka/TEXT_PLAN_AUDIT.csv',dtype=str,keep_default_na=False)
 assert not table.id.duplicated().any()
 for v in table.meeting_form:form(v)
 for stem in ('повест','дивиденд','выкуп','капитал','реорганиз'):
  table[stem]=table[stem].astype(int);assert table[stem].isin([0,1]).all()
 table['record']=table.record_date.map(record_date);table=table.set_index('id')
 assert set(active.id.astype(str))<=set(table.index)
 return active,table

@lru_cache(None)
def forecasts(period,h,n):
 assert APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file()
 base=old.old.frozen(period,h).copy();frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14);base[col]=frozen[col].to_numpy()
 active,table=text_inputs();PF=old.projected(base,period,h)
 #Version/date admission occurs before inspecting any content.
 row_lookup={(r.date,r.ticker):i for i,r in enumerate(base.itertuples(index=False))}
 assert len(row_lookup)==len(base);x=np.zeros((len(base),3))
 for row in active.itertuples(index=False):
  i=row_lookup.get((row.date,row.ticker))
  if i is None:continue
  assert row.known<=row.date
  text=table.loc[str(row.id)]
  joined=type('Message',(),dict(plan=row.plan,record=text.record,meeting_form=text.meeting_form,**{s:int(text[s]) for s in ('повест','дивиденд','выкуп','капитал','реорганиз')}))
  x[i]=np.maximum(x[i],one_message(joined,PF[i],n))
 assert np.isin(x,[0,1]).all()
 for i in range(3):COVERAGE.append(dict(n=n,period=period,h=h,channel=f'x{i+1}',ones=int(x[:,i].sum()),rows=len(x)))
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
 coverage=pd.DataFrame(COVERAGE).drop_duplicates();mine=coverage.loc[coverage.n.eq(n)].pivot(index=['period','h'],columns='channel',values='ones').sort_index()
 stored=pd.read_csv(ROOT/f'krug_{n}/COVER.csv').set_index(['period','h']).sort_index()
 pd.testing.assert_frame_equal(mine,stored[['x1','x2','x3']],check_names=False,check_exact=True)
 pd.DataFrame(COVERAGE).drop_duplicates().to_csv(ROOT/'proverka/COVERAGE_399_401_INDEPENDENT.csv',index=False)
 print('PASS independent coverage, explicit zeros',n,flush=True)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=tuple(RULES));p.add_argument('--approved',action='store_true');p.add_argument('--no-benchmarks',action='store_true');a=p.parse_args();APPROVED=a.approved;assert APPROVED
 for n in a.n or RULES:audit(n,not a.no_benchmarks)
