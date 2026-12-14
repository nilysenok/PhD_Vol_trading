"""Independent K387–389 cross-scale directed risk-type matrix transfer."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked381',Path(__file__).with_name('krugi381_383.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (384,385,386)};metrics.old.RULES.update(RULES)
FLOW={384:(382,381),385:(381,382),386:(383,382)};APPROVED=set();CALENDAR=[];NUMERICAL=[]


def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file(),'Wait for individual published REZ'


def pair_features(query,h,source,target):
 output=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  g=source.get(ticker);f=target.get(ticker)
  if g is None or g.empty:continue
  assert f is not None;pd.testing.assert_index_equal(g.index,f.index)
  dates=g.index.to_numpy();src=np.array(g[['D1','D2','D3']],dtype=float,order='C',copy=True);dest=np.array(f[['D1','D2','D3']],dtype=float,order='C',copy=True)
  pos=np.searchsorted(dates,query.iloc[ix].date.to_numpy(),side='left')-1;keep=pos>=0;rows=ix[keep];at=pos[keep];observed[rows]=dates[at]
  cache={}
  for i,j in zip(rows,at):
   if j<h+251 or (query.date.iloc[i]-pd.Timestamp(dates[j])).days>7:continue
   if j not in cache:
    previous=src[j-251-h:j+1-h];current=dest[j-251:j+1]
    assert previous.shape==current.shape==(252,3) and np.isfinite(previous).all() and np.isfinite(current).all()
    R=np.linalg.solve(np.eye(3)+previous.T@previous,previous.T@current)
    cache[j]=src[j]@R
   output[i]=cache[j]
 valid=~pd.isna(observed);assert (observed[valid]<query.date.to_numpy()[valid]).all()
 return output,observed


@lru_cache(None)
def history(period):
 end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
 raw=old.labels.source(end);assert raw.date.le(end).all();result={};indices=[]
 for n in (381,382,383):
  result[n],days=old.contrasts(raw,n);indices.append(days)
  CALENDAR.append(dict(period=period,input=n,full_dates=len(days),first_full=str(days.min().date()),last_full=str(days.max().date()),D_dates=len(result[n][sorted(result[n])[0]]),first_D=str(result[n][sorted(result[n])[0]].index.min().date())))
 for days in indices[1:]:pd.testing.assert_index_equal(days,indices[0])
 #All source/target coordinate rows are the same complete-calendar lattice.
 for ticker in result[381]:
  for n in (382,383):pd.testing.assert_index_equal(result[381][ticker].index,result[n][ticker].index)
 return result


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.frozen(period,h).copy();stored=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],stored[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],stored[col],rtol=1e-12,atol=1e-14);base[col]=stored[col].to_numpy()
 histories=history(period);left,right=FLOW[n];x,date=pair_features(base,h,histories[left],histories[right]);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=old.slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),rows=len(p)))
  out[rule]=p
 return out


def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: mean|x|, mean|x*b| before clipping,all3h PASS',flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(CALENDAR).to_csv(ROOT/f'proverka/CALENDAR_{n}.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/CROSS_SCALE_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
