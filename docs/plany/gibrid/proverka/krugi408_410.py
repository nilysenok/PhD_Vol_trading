"""Independent K411–413 gaps between adjacent union-calendar trading windows."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked405',Path(__file__).with_name('krugi405_407.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (408,409,410)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


def ratios(g,a,b,n):
 g=np.asarray(g,float);a=np.asarray(a,float);b=np.asarray(b,float);assert g.shape==a.shape==b.shape and g.ndim==1 and len(g)>=13 and np.isfinite(np.column_stack([g,a,b])).all()
 V=g*g+a*a+b*b
 if n==408:numer=np.column_stack([g*g,a*a,2*g*a]);den=V
 elif n==409:numer=np.column_stack([2*g*b*(g<0),2*g*b*(g>0),2*a*b]);den=V
 else:
  assert n==410
  #Explicit leave-one-out median; not a mean or an inclusive market median.
  m=np.array([np.median(np.delete(g,j)) for j in range(len(g))]);e=g-m
  numer=np.column_stack([m*m,e*e,2*e*(a+b)]);den=m*m+e*e+a*a+b*b
 result=np.divide(numer,den[:,None],out=np.zeros_like(numer),where=den[:,None]>0);result[V==0]=0.
 return result


def daily(frame,n,universe=old.old.bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any();p=frame.copy();assert set(p.ticker)<=set(universe)
 p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;p=p.loc[p.minute.between(600,1100)]
 assert np.isin(p.minute,np.arange(600,1101,10)).all()
 prices=p[['open','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
 dates=np.sort(p.date.unique());grids={}
 for date,block in p.groupby('date',sort=True):
  O=block.pivot(index='ticker',columns='minute',values='open').reindex(index=list(universe),columns=np.arange(600,1101,10))
  C=block.pivot(index='ticker',columns='minute',values='close').reindex(index=list(universe),columns=np.arange(600,1101,10));valid=np.isfinite(O.to_numpy()).all(axis=1)&np.isfinite(C.to_numpy()).all(axis=1);grids[pd.Timestamp(date)]=(O.to_numpy(),C.to_numpy(),valid)
 out=[];unit_date=pd.Timestamp('2015-01-20');names=np.array(universe)
 for previous,current in zip(dates[:-1],dates[1:]):
  previous,current=pd.Timestamp(previous),pd.Timestamp(current)
  if (current-previous).days>7:continue
  O0,C0,v0=grids[previous];O,C,v=grids[current];valid=v0&v
  if previous<unit_date<=current:valid &= names!='IRAO'
  ix=np.flatnonzero(valid)
  if not len(ix):continue
  raw_ratio=O[ix,0]/C0[ix,50]
  assert np.isfinite(raw_ratio).all() and (raw_ratio>=.1).all() and (raw_ratio<=10.).all(),'Opening/prior-close outside [one tenth,10]; stop before metrics'
  if len(ix)<13:continue
  g=np.log(raw_ratio);a=np.log(C[ix,5]/O[ix,0]);b=np.log(C[ix,50]/C[ix,5])
  np.testing.assert_allclose(g+a+b,np.log(C[ix,50]/C0[ix,50]),rtol=1e-12,atol=1e-14)
  x=ratios(g,a,b,n);piece=pd.DataFrame(x,columns=['x1','x2','x3']);piece['ticker']=names[ix];piece['date']=current;out.append(piece)
 return pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=['ticker','date','x1','x2','x3'])


@lru_cache(None)
def history(period,n):
 require_gate(n);return old.centered(daily(old.raw(period),n))


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.old.frozen(period,h);x,date=old.old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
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
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: mean|x|,mean|x*b| before clipping,all3h PASS',flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/INTERWINDOW_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
