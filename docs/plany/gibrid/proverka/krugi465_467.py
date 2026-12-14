"""Independent K468–470: direct-derivative convex harmonic experts."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked462',Path(__file__).with_name('krugi462_464.py'));expert=importlib.util.module_from_spec(spec);spec.loader.exec_module(expert)
metrics,core,ROOT,DATA,BASE=expert.metrics,expert.core,expert.ROOT,expert.DATA,expert.BASE
RULES={n:('P5','P22','P63') for n in (465,466,467)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def gradient(w,r,y,penalty,prior):
 return float(np.sum(r*(y-1/(1+w*r))))+penalty*(w-prior)

def minimize(r,y,penalty,prior):
 r=np.asarray(r,float);y=np.asarray(y,float);assert r.shape==y.shape and np.isfinite(r).all() and (r>-1).all() and np.isfinite(y).all() and (y>0).all() and penalty>0 and 0<=prior<=1
 if len(r)==0:return float(prior)
 if gradient(0.,r,y,penalty,prior)>=0:return 0.
 if gradient(1.,r,y,penalty,prior)<=0:return 1.
 lo=0.;hi=1.
 for iteration in range(64):
  mid=lo+(hi-lo)/2
  if gradient(mid,r,y,penalty,prior)>0:hi=mid
  else:lo=mid
 return lo+(hi-lo)/2

def harmonic(F0,F1,w):
 F0=np.asarray(F0,float);F1=np.asarray(F1,float);w=np.asarray(w,float)
 assert np.isfinite(np.column_stack([F0,F1,w])).all() and (F0>0).all() and (F1>0).all() and ((w>=0)&(w<=1)).all()
 r=F0/F1-1;F=F0/(1+w*r);F=np.where(w==0,F0,np.where(w==1,F1,F))
 return F

def weights(p,F1,k,history_mask=None,query_mask=None):
 r=p[BASE].to_numpy()/np.asarray(F1,float)-1;y=p.rv.to_numpy()/p[BASE].to_numpy();target=p.tp.to_numpy();names=p.ticker.to_numpy();enabled=np.ones(len(p),bool) if history_mask is None else np.asarray(history_mask,bool);queried=np.ones(len(p),bool) if query_mask is None else np.asarray(query_mask,bool)
 ids=np.flatnonzero(enabled);order=ids[np.argsort(target[ids],kind='stable')];local={}
 for ticker in p.ticker.unique():
  own=ids[names[ids]==ticker];local[ticker]=own[np.argsort(target[own],kind='stable')]
 market=np.zeros(len(p));personal=np.zeros(len(p))
 for date,rows in p.groupby('date',sort=True).indices.items():
  rows=np.asarray(rows);rows=rows[queried[rows]]
  if len(rows)==0:continue
  history=order[:np.searchsorted(target[order],np.datetime64(date),side='left')];m=minimize(r[history],y[history],17,0.);market[rows]=m
  assert len(history)==0 or (target[history]<np.datetime64(date)).all()
  for i in rows:
   own=local[names[i]];own=own[:np.searchsorted(target[own],np.datetime64(date),side='left')];personal[i]=minimize(r[own],y[own],k,m)
 return market,personal

@lru_cache(None)
def frozen_expert(period,h,n):
 previous=n-3;expert.APPROVED.add(previous);expert.forecasts(period,h,previous)
 # Archived expert forecasts become fixed binary inputs after full independent reconstruction.
 return {rule:pd.read_parquet(DATA/f'krug_{previous}/H{previous}_{rule}_{period}_h{h}.parquet') for rule in RULES[n]}

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);out={}
 for rule,p0 in frozen_expert(period,h,n).items():
  p=p0.copy();F1=p[f'H{n-3}_{rule}'].to_numpy();market,personal=weights(p,F1,int(rule[1:]));p['market_weight']=market;p['personal_weight']=personal;p['F1']=F1
  name=f'H{n}_{rule}';p[name]=harmonic(p[BASE],F1,personal)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('ticker','date','tp','rv','source_date',BASE,'B','x1','x2','x3','b1','b2','b3',f'H{n-3}_{rule}','F1'):pd.testing.assert_series_equal(p[col],saved[col],check_names=False,check_exact=True)
  for col in ('market_weight','personal_weight',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dw_market=float(abs(market-saved.market_weight).max()),max_dw_personal=float(abs(personal-saved.personal_weight).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
  print('PASS direct derivative64bisections',n,period,h,rule,flush=True)
 return out

def channels_and_weights(n):
 channels=[];control=[]
 for h in (1,5,22):
  for period in ('full','T2019','extended'):
   p=forecasts(period,h,n)['P22'];control.append(dict(h=h,period=period,mean_market=float(p.market_weight.mean()),mean_personal=float(p.personal_weight.mean()),zero_market=float(p.market_weight.eq(0).mean()),zero_personal=float(p.personal_weight.eq(0).mean())))
   if period=='T2019':
    for j in (1,2,3):channels.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 for rows,path,key in [(channels,ROOT/f'deep_{n}/CHANNELS.csv',['h','channel']),(control,ROOT/f'krug_{n}/WEIGHTS.csv',['h','period'])]:
  own=pd.DataFrame(rows).set_index(key).sort_index();saved=pd.read_csv(path).set_index(key).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[own.columns].to_numpy(),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS internal expert before weight; WEIGHTS9 row-weighted controls',n,flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'F1','B','x1','x2','x3','b1','b2','b3','market_weight','personal_weight'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels_and_weights(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/HARMONIC_NUMERICS_{n}.csv',index=False)
 pd.DataFrame(expert.previous.MANIFEST).to_csv(ROOT/f'proverka/SECTOR{n}_INPUT_AUDIT.csv',index=False)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=RULES);args=parser.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
