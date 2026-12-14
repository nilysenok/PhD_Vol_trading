"""Independent K273–275 PUBLIC forecast dates with PIT DVCA additions."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked267',Path(__file__).with_name('krugi267_269.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
stream=old.old;metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (270,271,272)}
metrics.old.RULES.update(RULES)

def combine_dates(origin,fixed,public):return np.where(origin.lt('2025-03-01'),fixed,public)

@lru_cache(None)
def projection(period,h):
 base=stream.old.frozen(period,h)
 raw=pd.read_parquet(DATA/f'krug_84/H84_A_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','Q','Q_fixed'])
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],raw[['ticker','date','tp','rv']],check_exact=True)
 fixed=stream.dvca.target(base.date,h,True).to_numpy()
 np.testing.assert_array_equal(fixed,raw.Q_fixed.to_numpy())
 result=combine_dates(base.date,fixed,raw.Q.to_numpy())
 legacy=pd.read_parquet(DATA/f'krug_87/H87_PF_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','PF'])
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],legacy[['ticker','date','tp','rv']],check_exact=True)
 np.testing.assert_array_equal(result,legacy.PF.to_numpy())
 return result

def additions(rows,PF,versions,prices):
 price,observed=stream.dvca.prior_prices(rows,prices);legacy=rows.date.lt('2023-07-31').to_numpy();out=[]
 for fixed in (False,True):
  total=np.zeros(len(rows))
  for ev in versions.itertuples():
   active=rows.ticker.eq(ev.ticker)&rows.date.ge(ev.known)&rows.date.lt(ev.stop)&rows.date.le(ev.record)
   if not active.any():continue
   late=stream.dvca.back(ev.record,fixed);early=stream.dvca.shift(late,-1,fixed)
   hit=active.to_numpy()&((legacy&(PF==early.to_datetime64()))|(~legacy&(PF==late.to_datetime64())))
   total[hit]+=ev.amount
  active=total>0;y=np.zeros(len(rows));y[active]=total[active]/price[active]
  assert np.isfinite(y).all() and (y>=0).all() and (y<1).all()
  assert (observed[active]<rows.date.to_numpy()[active]).all()
  out.append(.75*y*y)
 return np.column_stack(out)

@lru_cache(None)
def targets(period,h):
 base=stream.old.frozen(period,h);_,prices=metrics.inputs()
 return additions(base,projection(period,h),stream.dvca.events(period),prices)

def lookup(frame,dates):
 if frame.empty:return np.zeros((len(dates),2))
 sums=frame.groupby('tp')[['g','H']].sum().cumsum();pos=sums.index.searchsorted(dates,side='left')
 return np.vstack([np.zeros((1,2)),sums.to_numpy()])[pos]

def shift_weight(history,T,query,k):
 slope=(history.C.to_numpy()*(T-history.D.to_numpy())/history[BASE].to_numpy())
 g=slope*(np.clip(history.rv.to_numpy()/history[BASE].to_numpy(),.125,8.)-1)
 t=history[['ticker','tp']].copy();t['g']=g;t['H']=slope*slope
 global_values=lookup(t,query.date);d=global_values[:,0]/(17+global_values[:,1]);v=np.zeros(len(query))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  local=lookup(t.loc[t.ticker.eq(ticker)],query.iloc[ix].date)
  v[ix]=np.clip((local[:,0]+k*d[ix])/(k+local[:,1]),0,1)
 return v

def forecasts(period,h,n):
 base=stream.old.frozen(period,h);j=targets(period,h);T=j[:,0] if n==270 else j[:,1] if n==271 else j.mean(axis=1)
 PF=projection(period,h);out={}
 for rule in RULES[n]:
  p=base.copy();p['PF']=PF;p['J']=T;p['shiftW']=shift_weight(base,T,base,int(rule[1:]))
  p['Dnew']=base.D.to_numpy()+p.shiftW.to_numpy()*(T-base.D.to_numpy())
  p[f'H{n}_{rule}']=old.apply(base,p.Dnew.to_numpy())
  source=pd.read_parquet(DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet',columns=['PF'])
  np.testing.assert_array_equal(PF,source.PF.to_numpy());out[rule]=p
 return out

def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'J','shiftW','Dnew'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args();stream.inventory()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
