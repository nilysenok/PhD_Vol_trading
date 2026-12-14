"""Independent K510 fixed 252-session variance profiles and protected cash."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
source=load('krugi411_413');labels=load('krugi315_317');metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES=('P5','P22','P63');metrics.old.RULES[507]=RULES
ENDS={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'};APPROVED=False;MANIFEST=[];NUMERICAL=[]
def gate():assert APPROVED,'Wait for explicit root permission after synthetic tests'

@lru_cache(None)
def weights(h):
 assert h in (1,5,22);t=np.arange(252,dtype=float)+.5;w=1/((h+t)*t**.6);return w/w.sum()

def estimate(rv,jump,h):
 rv=np.asarray(rv,float);jump=np.asarray(jump,float);assert rv.shape==jump.shape==(252,) and np.isfinite(rv).all() and np.isfinite(jump).all() and (rv>0).all() and (jump>=0).all() and (jump<=rv).all()
 w=weights(h);log=np.log(rv);m=np.sum(w*log);variance=np.sum(w*(log-m)**2);c=rv-jump
 values=np.array([np.exp(m+variance/2),np.sum(w*np.sqrt(c))**2+np.mean(jump),np.sum(w*c)+np.sum(w*w*jump)/np.sum(w*w)])
 assert np.isfinite(values).all() and (values>0).all();return values

def normalize(raw):
 p=raw.loc[raw.rv.gt(0),['ticker','date','rv','jump']].sort_values(['ticker','date']).reset_index(drop=True);assert not p.duplicated(['ticker','date']).any();assert np.isfinite(p[['rv','jump']]).all(axis=None) and p.jump.ge(0).all() and p.jump.le(p.rv).all();return p

def level(history,query,U,h):
 X=np.repeat(np.asarray(U,float)[:,None],3,axis=1);ready=np.zeros(len(query),bool);observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=history.loc[history.ticker.eq(ticker)].sort_values('date');rv=p.rv.to_numpy();jump=p.jump.to_numpy();pos=p.date.searchsorted(query.iloc[ix].date,side='left')
  for i,end in zip(ix,pos):
   if end<252:continue
   X[i]=estimate(rv[end-252:end][::-1],jump[end-252:end][::-1],h);ready[i]=True;observed[i]=p.date.iloc[end-1].to_datetime64()
 valid=~pd.isna(observed);assert (observed[valid]<query.date.to_numpy()[valid]).all();return X,ready,observed

def prediction(p,X,ready,j):
 U=(p.w*p.f_harj+(1-p.w)*p.L).to_numpy();F=(p.C*(p.M*(.75*U+.25*X[:,j])+p.D)).to_numpy();F[~ready]=p[BASE].to_numpy()[~ready]
 beta=np.zeros_like(X);beta[:,j]=.25*p.C.to_numpy()*p.M.to_numpy();B=np.log(F/p[BASE].to_numpy());return F,B,beta

@lru_cache(None)
def history(period):
 gate();end=pd.Timestamp(ENDS[period]);raw=pd.read_parquet(labels.LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',end)])
 assert raw.date.ge('2014-01-01').all() and raw.date.le(end).all() and raw.ticker.nunique()==17 and not raw.duplicated(['ticker','date']).any()
 p=normalize(raw);MANIFEST.append(dict(period=period,raw_rows=len(raw),positive_rows=len(p),min_date=str(p.date.min()),max_date=str(p.date.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()));return p

@lru_cache(None)
def forecasts(period,h,n=507):
 gate();assert n==507;base=source.stream(period,h);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready,observed=level(history(period),base,U,h);out={}
 for j,rule in enumerate(RULES):
  p=base.copy();F,B,beta=prediction(base,X,ready,j);p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=observed;p[f'H507_{rule}']=F
  saved=pd.read_parquet(DATA/f'krug_507/H507_{rule}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',f'H507_{rule}'):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'source_date' in saved:np.testing.assert_array_equal(observed,saved.source_date.to_numpy())
  if 'ready' in saved:np.testing.assert_array_equal(ready,saved.ready.to_numpy())
  np.testing.assert_array_equal(F[~ready],base[BASE].to_numpy()[~ready]);NUMERICAL.append(dict(period=period,h=h,rule=rule,rows=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[f'H507_{rule}']).max())));out[rule]=p
 return out

def channels():
 saved=pd.read_csv(ROOT/'deep_507/CHANNELS.csv');hasrule='rule' in saved;rows=[]
 for h in (1,5,22):
  allp=forecasts('T2019',h)
  for rule in RULES if hasrule else ('P22',):
   p=allp[rule]
   for j in (1,2,3):
    row=dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean()))
    if hasrule:row['rule']='H507_'+rule
    rows.append(row)
 keys=['h','rule','channel'] if hasrule else ['h','channel'];own=pd.DataFrame(rows).set_index(keys).sort_index();other=saved.set_index(keys).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own[['mean_x','mean_abs']],other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14);print('507 CHANNELS PASS',len(rows),flush=True)

def audit():
 gate();metrics.audit(507,predict=forecasts,rules=RULES,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[507]=RULES;core.binding.retained_baseline(507);metrics.old.rmse_comparison(507)
 for rule in RULES:metrics.old.benchmark_tables(507,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/STATE507_INPUT_AUDIT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/MEMORY_NUMERICS_507.csv',index=False)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--approved',action='store_true');args=q.parse_args();APPROVED=args.approved;audit()
