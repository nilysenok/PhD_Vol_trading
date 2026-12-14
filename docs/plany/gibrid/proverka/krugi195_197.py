"""Independent K198–200 early validation priors, no fitting or new validation scores."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import json
import numpy as np
import pandas as pd


def load(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


aux=load('krugi129_131');metrics=load('krugi153_155');binding=load('krugi159_161')
ROOT,DATA=metrics.ROOT,metrics.DATA;BASE='H152_P22';RULES={n:('P5','P22','P63') for n in (195,196,197)}
UNIVERSE=binding.UNIVERSE;metrics.old.RULES.update(RULES)


def validation_rows(frame,year):return frame.loc[frame.date.dt.year.eq(year)&frame.tp.dt.year.eq(year)].copy()


def selected_train(part,h):
 record=next(r for r in part['validation'] if r['h']==h and r['spec']==part['chosen'])
 return record,record['train']


@lru_cache(None)
def validation_signals(period,h):
 year=2016 if period=='full' else 2018;key=None;signals=[];maximum=0.
 for n in range(126,132):
  frozen=json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text());part=frozen[period]
  assert part['validation_year']==year
  record,model=selected_train(part,h)
  frame=aux.core.training(f'{year}-12-31',h,n);train=frame.loc[frame.tp.dt.year.lt(year)]
  val=validation_rows(frame,year).reset_index(drop=True)
  assert len(val)==record['n'] and len(train)==model['count']
  assert pd.Timestamp(model['last_tp'])==train.tp.max()<val.date.min()
  assert val.date.dt.year.eq(year).all() and val.tp.dt.year.eq(year).all()
  S=aux.core.signal(val,model)
  assert np.isfinite(S).all() and np.all(S>0)
  ratio=val.y.to_numpy()/S;loss=ratio-1-np.log(ratio)
  old_score=float(pd.Series(loss).groupby(val.ticker).mean().mean())
  np.testing.assert_allclose(old_score,record['m17'],rtol=2e-10,atol=2e-12)
  maximum=max(maximum,abs(old_score-record['m17']))
  current=val[['ticker','date','tp','y']]
  if key is None:key=current.copy()
  else:pd.testing.assert_frame_equal(key,current,check_exact=True)
  signals.append(S)
 print('PASS frozen validation.train inputs',period,h,'six old metrics, max repeat delta',maximum,flush=True)
 return key,np.column_stack(signals)


def ratios(frame,R,relative):
 R=np.asarray(R,float);assert np.isfinite(R).all() and np.all(R>0)
 if relative:
  series=pd.Series(R,index=frame.index);group=series.groupby(frame.tp)
  divider=group.transform('median').where(group.transform('count').ge(12),1.).to_numpy()
  R=R/divider
 return np.clip(R,.125,8.)


def calibration(frame,R,relative,universe=UNIVERSE):
 value=ratios(frame,R,relative);mean=float(value.mean())
 p=frame[['ticker']].assign(value=value).groupby('ticker').value.agg(['sum','count']).reindex(universe).fillna(0.)
 q=(p['sum']+63*mean)/(p['count']+63)
 return q/q.mean()


@lru_cache(None)
def all_parameters():
 rows=[]
 for period in ('full','T2019'):
  for h in (1,5,22):
   frame,S=validation_signals(period,h)
   ordinary=frame.y.to_numpy()/np.exp(np.log(S[:,:3]).mean(axis=1))
   robust=frame.y.to_numpy()/np.exp(np.log(S[:,3:]).mean(axis=1))
   for n,R,relative in [(195,ordinary,False),(196,robust,False),(197,robust,True)]:
    q=calibration(frame,R,relative)
    np.testing.assert_allclose(q.mean(),1.,rtol=0,atol=5e-16)
    for ticker,value in q.items():rows.append(dict(ticker=ticker,q=value,period=period,h=h,n=n))
 own=pd.DataFrame(rows).set_index(['n','period','h','ticker']).sort_index()
 saved=pd.read_csv(ROOT/'PRIORS_195_197.csv').set_index(['n','period','h','ticker']).sort_index()
 assert len(own)==len(saved)==306 and own.index.is_unique and saved.index.is_unique
 pd.testing.assert_index_equal(own.index,saved.index)
 np.testing.assert_allclose(own.q,saved.q,rtol=1e-12,atol=1e-14)
 print('PASS all306 preregistered early priors; no refit and no new validation evaluation',flush=True)
 return own


def correction(history,query,prior,k):
 error=np.clip(history.rv.to_numpy(float)/history[BASE].to_numpy(float),.125,8.)
 U=np.empty(len(query))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  rows=np.flatnonzero(history.ticker.to_numpy()==ticker);rows=rows[np.argsort(history.tp.to_numpy()[rows],kind='stable')]
  count=np.searchsorted(history.tp.to_numpy()[rows],query.iloc[ix].date.to_numpy(),side='left')
  total=np.r_[0.,np.cumsum(error[rows])][count]
  U[ix]=(total+k*float(prior.loc[ticker]))/(count+k)
 return U


def forecasts(period,h,n):
 base=metrics.prior(period,h)['P22'];early='full' if period=='extended' else period
 q=all_parameters().xs((n,early,h),level=('n','period','h')).q
 out={}
 for rule in RULES[n]:
  p=base.copy();p['q']=p.ticker.map(q).to_numpy();p['U']=correction(base,base,q,int(rule[1:]))
  p[f'H{n}_{rule}']=p[BASE]*np.sqrt(p.U);out[rule]=p
 return out


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'q','U'))
 binding.RULES[n]=RULES[n];binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)


if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='*',type=int,choices=RULES)
 parser.add_argument('--no-benchmarks',action='store_true');args=parser.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
