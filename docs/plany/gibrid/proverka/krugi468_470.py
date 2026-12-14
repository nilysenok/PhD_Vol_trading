"""Independent K471–473 synchronous intrabar threshold categories."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi375_377');slopes=load('krugi165_167')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (468,469,470)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


base_source=load('krugi411_413')


def variance(r):
 r=np.asarray(r,float);assert r.ndim==2 and r.shape[1]==51 and np.isfinite(r).all()
 triples=np.stack([np.abs(r[:,:-2]),np.abs(r[:,1:-1]),np.abs(r[:,2:])],axis=2)
 return np.pi/(6-4*np.sqrt(3)+np.pi)*np.mean(np.median(triples,axis=2)**2,axis=1)


def exceeds(square,limit):return np.asarray(square)>np.asarray(limit)[:,None]


def moments(r,limit,n):
 square=np.asarray(r)**2;J=exceeds(square,limit);count=J.sum(axis=0)
 category=(count==1) if n==468 else ((count>=2)&(count<=5)) if n==469 else count>=6
 assert n in (468,469,470)
 chosen=J&category[None,:];own=chosen.sum(axis=1);C=np.minimum(square,np.asarray(limit)[:,None]).sum(axis=1);P=own/51
 S=np.divide(np.where(chosen,square-np.asarray(limit)[:,None],0.).sum(axis=1),own,out=np.zeros(len(r)),where=own>0)
 return np.column_stack([C,P,S])


def daily(frame,n,universe=old.bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any();p=frame.copy();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;assert np.isin(p.minute,np.arange(600,1101,10)).all();blocks=[]
 for date,group in p.groupby('date',sort=True):
  grid=group.pivot(index='ticker',columns='minute',values='r').reindex(index=list(universe),columns=np.arange(600,1101,10));grid=grid.loc[np.isfinite(grid).all(axis=1)]
  if len(grid)<13:continue
  r=np.ascontiguousarray(grid.to_numpy());V=variance(r);valid=V>0
  if valid.sum()<13:continue
  values=moments(r[valid],9*V[valid],n);block=pd.DataFrame(values,columns=['Cday','Pday','Sday']);block['date']=date;block['ticker']=grid.index.to_numpy()[valid];blocks.append(block)
 return pd.concat(blocks,ignore_index=True) if blocks else pd.DataFrame(columns=['ticker','date','Cday','Pday','Sday'])


def average(block):
 C=block[:,0].mean();P=block[:,1].mean();weight=block[:,1].sum();S=np.sum(block[:,1]*block[:,2])/weight if weight>0 else 0.
 return C,P,S


def contrast(short,long):
 c,p,s=average(short);C,P,S=average(long);dc=c+C;ds=s+S+C/51
 return np.array([(c-C)/dc if dc>0 else 0.,p-P,(s-S)/ds if ds>0 else 0.])


def query_features(query,data,h):
 x=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=data.loc[data.ticker.eq(ticker)].sort_values('date');v=np.ascontiguousarray(p[['Cday','Pday','Sday']].to_numpy());positions=p.date.searchsorted(query.iloc[ix].date,side='left')
  for i,pos in zip(ix,positions):
   if pos<h+63:continue
   day=p.date.iloc[pos-1];observed[i]=day.to_datetime64();assert day<query.date.iloc[i]
   if (query.date.iloc[i]-day).days>7:continue
   x[i]=contrast(v[pos-h:pos],v[pos-h-63:pos-h])
 return x,observed


@lru_cache(None)
def history(period,n):
 require_gate(n);return daily(old.raw(period),n)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=base_source.stream(period,h);x,date=query_features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  if n in (469,470):
   reference=pd.read_parquet(DATA/f'krug_468/H468_{rule}_{period}_h{h}.parquet');pd.testing.assert_series_equal(saved.source_date,reference.source_date,check_names=False,check_exact=True);np.testing.assert_array_equal(saved.x1,reference.x1)
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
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
 channels(n);pd.DataFrame(old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/INTRABAR_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
