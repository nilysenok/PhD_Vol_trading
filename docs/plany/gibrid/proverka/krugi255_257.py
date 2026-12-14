"""Independent K258–260 dividend-only response of verified DVCA variants."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi216_218');dvca=load('krugi147_149');dvca.APPROVED=True
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (255,256,257)}
metrics.old.RULES.update(RULES)

def inventory():
 checker=load('region_index_audit');identities=pd.read_csv(ROOT/'proverka/region_isin17.csv')
 mapping=dict(zip(identities['isin'],identities.ticker));total=0
 for year in range(2016,2026):
  raw=DATA/f'disclosure_g005/{year}'
  checker.audit(ROOT/f'disclosure_g005/index/{year}',raw,mapping)
  manifest=pd.read_csv(ROOT/f'proverka/region_html_manifest{year}.csv')
  for row in manifest.itertuples():
   path=raw/f'{row.news_id}.html'
   assert hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256
  total+=len(manifest)
 print('PASS independently reviewed DVCA index completeness and HTML hashes 2016–2025:',total,flush=True)

def bank(rows,h,versions,prices):
 price,observed=dvca.prior_prices(rows,prices);legacy=rows.date.lt('2023-07-31').to_numpy();output=[]
 for fixedQ,fixedE in [(False,False),(True,True),(False,True),(True,False)]:
  Q=dvca.target(rows.date,h,fixedQ).to_numpy();amount=np.zeros(len(rows))
  for ev in versions.itertuples():
   eligible=rows.ticker.eq(ev.ticker)&rows.date.ge(ev.known)&rows.date.lt(ev.stop)&rows.date.le(ev.record)
   if not eligible.any():continue
   late=dvca.back(ev.record,fixedE);early=dvca.shift(late,-1,fixedE)
   hit=eligible.to_numpy()&((legacy&(Q==early.to_datetime64()))|(~legacy&(Q==late.to_datetime64())))
   amount[hit]+=ev.amount
  active=amount>0;y=np.zeros(len(rows));y[active]=amount[active]/price[active]
  assert np.isfinite(y).all() and (y>=0).all() and (y<1).all()
  assert (observed[active]<rows.date.to_numpy()[active]).all()
  output.append(y*y)
 return np.column_stack(output)

@lru_cache(None)
def additions(period,h):
 base=old.frozen(period,h);_,prices=metrics.inputs()
 j=bank(base,h,dvca.events(period),prices)
 # These three streams were independently checked in rounds147–149.
 for n,value in [(147,j[:,0]),(148,j[:,1]),(149,j.mean(axis=1))]:
  source=pd.read_parquet(DATA/f'krug_{n}/H{n}_W75_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','J'])
  pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
  np.testing.assert_allclose(value,source.J,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(base.D,.75*(j[:,0]+j[:,1]+j.mean(axis=1))/3,rtol=1e-12,atol=1e-14)
 return j

def design(base,j,n):
 agree=np.count_nonzero(j>0,axis=1)/4.;share=(base.C*base.D/base[BASE]).to_numpy()
 if n==255:phi=np.column_stack([np.ones(len(base)),agree,agree==1])
 elif n==256:phi=np.column_stack([np.ones(len(base)),share,share*share])
 elif n==257:phi=np.column_stack([np.ones(len(base)),(base.state.to_numpy(int)&1)>0,(base.state.to_numpy(int)&2)>0])
 else:raise ValueError(n)
 return agree,phi,share[:,None]*phi

def apply(base,factor):
 result=base[BASE].to_numpy().copy();active=base.D.to_numpy()>0
 adjusted=base.C*(base.M*(base.w*base.f_harj+(1-base.w)*base.L)+base.D*factor)
 result[active]=adjusted.to_numpy()[active]
 return result

def forecasts(period,h,n):
 base=old.frozen(period,h);agree,phi,x=design(base,additions(period,h),n);out={}
 for rule in RULES[n]:
  p=base.copy();_,beta=core.regression(base,x,base,x,int(rule[1:]))
  p['agree']=agree;p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta
  p['Jmul']=np.exp(np.clip(np.sum(phi*beta,axis=1),-np.log(2),np.log(2)))
  p[f'H{n}_{rule}']=apply(base,p.Jmul.to_numpy());out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'agree','x1','x2','x3','b1','b2','b3','Jmul'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 inventory()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
