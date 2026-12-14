"""Independent admitted evaluation of frozen direct/capped/shared-tail means."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import subprocess
import hashlib
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).parent

def preflight():
 repo=HERE.parents[3]
 subprocess.run(['python3','-m','pytest','-q','tests/gl3v_gibrid/test_krugi366_368_audit.py','tests/gl3v_gibrid/test_krugi360_362_audit.py'],cwd=repo,check=True)
 subprocess.run(['python3',str(HERE/'krugi366_368_early.py')],cwd=repo,check=True)

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=[366,367,368]);parser.add_argument('--run-admitted',action='store_true');args=parser.parse_args()
 assert args.run_admitted,'Wait for separate parent signal'
 preflight()

def load(name):
 s=importlib.util.spec_from_file_location(name,HERE/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
prev=load('krugi348_350');early=load('krugi366_368_early')
metrics,core,ROOT,DATA,BASE=prev.metrics,prev.core,prev.ROOT,prev.DATA,prev.BASE
RULES={n:('P5','P22','P63') for n in (366,367,368)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]

@lru_cache(None)
def choice():
 report=json.loads((ROOT/'proverka/EARLY_366_368_CHECK.json').read_text());assert report['status']=='PASS'
 for k,p in [('choice_sha256',early.CHOICE),('card_sha256',early.CARD)]:assert report[k]==hashlib.sha256(p.read_bytes()).hexdigest()
 repo=ROOT.parents[2];relative='docs/plany/gibrid/early_366/CHOICE.json'
 commit=subprocess.check_output(['git','log','-1','--format=%H','--',relative],cwd=repo,text=True).strip();assert commit
 assert subprocess.check_output(['git','show',commit+':'+relative],cwd=repo)==early.CHOICE.read_bytes()
 return json.loads(early.CHOICE.read_text())

def frozen_model(item,n):
 rows=[]
 for ticker,states in item['table'].items():
  base=states['-1']
  for g in range(-1,3 if n==366 else 4):
   conditional=states[str(g)]
   rows.append(dict(ticker=ticker,g=g,Z0=base[0],R0=base[1],I0=base[2],Z1=conditional[0],R1=conditional[1],I1=conditional[2]))
 return dict(table=rows,L=item['excess'])

@lru_cache(None)
def history(period,n):
 assert n in APPROVED
 end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
 return early.old.history_states(early.old.early.states.source(end),n-6)

@lru_cache(None)
def forecasts(period,h,n):
 assert n in APPROVED
 item=choice()['T2019' if period=='T2019' else 'full'][str(h)][str(n)];model=frozen_model(item,n)
 base=prev.frozen(period,h);group,date=early.old.attach(base,history(period,n),n-6)
 query=base[['ticker']].assign(g=group);out={}
 for rule in RULES[n]:
  x=early.signal(query,model,rule,item[rule]['active']);u=np.clip(x.sum(axis=1),-np.log(2),np.log(2))
  np.testing.assert_array_equal(u[group==-1],0.)
  p=base.copy();p['early_group']=group;p['source_date']=date;p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=1.;p['B']=u
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(u)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  np.testing.assert_array_equal(group,saved.early_group)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,active=item[rule]['active'],max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),missing_group=int((group==-1).sum()),equal_base=int(saved[name].eq(saved[BASE]).sum()),rows=len(p)))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: mean|x| = mean|x*b|, fixed b=1, all3h PASS',flush=True)

def audit(n):
 assert n in APPROVED;choice()
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'early_group','x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/TAIL_MEAN_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 APPROVED.update(args.n)
 for n in args.n:audit(n)
