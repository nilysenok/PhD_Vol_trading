"""Independent frozen early jump-frequency/size groups and causal trust."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
prev=load('krugi348_350');early=load('krugi360_362_early')
metrics,core,ROOT,DATA,BASE=prev.metrics,prev.core,prev.ROOT,prev.DATA,prev.BASE
RULES={n:('P5','P22','P63') for n in (360,361,362)}
metrics.old.RULES.update(RULES);APPROVED=set();NUMERICAL=[]

@lru_cache(None)
def choice():
 report=json.loads((ROOT/'proverka/EARLY_360_362_CHECK.json').read_text());assert report['status']=='PASS'
 for k,p in [('choice_sha256',early.CHOICE),('card_sha256',early.CARD)]:assert report[k]==hashlib.sha256(p.read_bytes()).hexdigest()
 import subprocess
 assert subprocess.check_output(['git','show','9627994b0:docs/plany/gibrid/early_360/CHOICE.json'],cwd=ROOT.parents[2])==early.CHOICE.read_bytes()
 return json.loads(early.CHOICE.read_text())

def frozen_model(item,n):
 rows=[]
 for ticker,states in item['table'].items():
  base=states['-1']
  for g in range(-1,3 if n==360 else 4):
   conditional=states[str(g)]
   rows.append(dict(ticker=ticker,g=g,C0=base[0],P0=base[1],S0=base[2],C1=conditional[0],P1=conditional[1],S1=conditional[2]))
 return dict(table=rows)

def log_steps(T):
 x=np.log(T[:,1:]/T[:,:-1]);equal=T[:,3]==T[:,0]
 x[equal,2]=-(x[equal,0]+x[equal,1])
 return x

@lru_cache(None)
def history(period,n):
 assert n in APPROVED
 end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
 return early.history_states(early.early.states.source(end),n)

@lru_cache(None)
def forecasts(period,h,n):
 assert n in APPROVED
 item=choice()['T2019' if period=='T2019' else 'full'][str(h)][str(n)]
 base=prev.frozen(period,h);group,date=early.attach(base,history(period,n),n)
 query=base[['ticker']].assign(g=group);T=early.totals(query,frozen_model(item,n));x=log_steps(T) if item['active'] else np.zeros((len(base),3))
 np.testing.assert_array_equal(x[group==-1],0.)
 u=np.clip(x.sum(axis=1),-np.log(2),np.log(2));intensities=prev.trust(base,u);out={}
 for rule in RULES[n]:
  a=intensities[rule];p=base.copy();p['early_group']=group;p['source_date']=date;p[['x1','x2','x3']]=x
  p[['b1','b2','b3']]=np.repeat(a[:,None],3,axis=1);p['B']=a*u;p['u']=u;p['trust']=a
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  np.testing.assert_array_equal(group,saved.early_group)
  for col in ('x1','x2','x3','b1','b2','b3','B','u','trust',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,active=item['active'],max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_dtrust=float(abs(a-saved.trust).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),missing_group=int((group==-1).sum()),equal_base=int(saved[name].eq(saved[BASE]).sum()),rows=len(p)))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: mean|x|, mean|x*a| before clip(u),all3 horizons PASS',flush=True)

def audit(n,benchmarks=True):
 assert n in APPROVED;choice()
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'early_group','x1','x2','x3','b1','b2','b3','B','u','trust'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/EARLY_GROUP_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);p.add_argument('--run-admitted',action='store_true');args=p.parse_args()
 assert args.run_admitted,'Wait for separate parent signal'
 APPROVED.update(args.n)
 for n in args.n:audit(n)
