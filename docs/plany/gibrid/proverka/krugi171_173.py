"""Independent K174–176 raw RV variance/persistence/asymmetry features."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd


def load(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


a=load('krugi153_155');states=load('krugi66_71');binding=load('krugi159_161')
RULES={n:('P5','P22','P63') for n in (171,172,173)}
ENDS={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}
BASE='H152_P22';a.old.RULES.update(RULES)


def normalize(raw):
 p=raw[['ticker','date','rv']].sort_values(['ticker','date']).reset_index(drop=True)
 assert not p.duplicated(['ticker','date']).any()
 ratio=np.full(len(p),np.nan)
 for ticker,ix in p.groupby('ticker',sort=False).indices.items():
  values=p.rv.to_numpy(float)[ix]
  for j,row in enumerate(ix):
   prior=values[max(0,j-63):j];valid=prior[np.isfinite(prior)&(prior>0)]
   if len(valid)>=32 and np.isfinite(values[j]) and values[j]>0:ratio[row]=values[j]/np.median(valid)
 ratio=pd.Series(ratio,index=p.index).where(np.isfinite(ratio))
 market=ratio.groupby(p.date).transform('median').where(ratio.groupby(p.date).transform('count').ge(12))
 valid=np.isfinite(ratio)&ratio.gt(0)&np.isfinite(market)&market.gt(0)
 p=p.loc[valid,['ticker','date']].copy()
 p['r']=np.clip(np.log(ratio.loc[valid]),-2,2);p['m']=np.clip(np.log(market.loc[valid]),-2,2);p['u']=p.r-p.m
 return p.reset_index(drop=True)


def moments(data,n):
 p=data.sort_values(['ticker','date']).reset_index(drop=True).copy();u=p.u.to_numpy();m=p.m.to_numpy();r=p.r.to_numpy()
 if n==171:v=np.column_stack([u*u,m*m,u*m])
 elif n==172:
  lag=p.groupby('ticker')[['u','m']].shift().fillna(0.)
  v=np.column_stack([u*lag.u.to_numpy(),u*lag.m.to_numpy(),m*lag.u.to_numpy()])
 else:v=np.column_stack([np.maximum(u,0)**2,np.minimum(u,0)**2,np.maximum(r,0)*np.maximum(m,0)])
 p[['v1','v2','v3']]=v
 return p


def features(history,query,n):
 p=moments(history,n);out=np.zeros((len(query),3))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  g=p.loc[p.ticker.eq(ticker)].sort_values('date')
  if g.empty:continue
  # Separate rolling means avoid cancellation of long expanding prefixes.
  short=g[['v1','v2','v3']].rolling(22,min_periods=1).mean().to_numpy()
  long=g[['v1','v2','v3']].rolling(252,min_periods=1).mean().to_numpy()
  pos=g.date.searchsorted(query.iloc[ix].date,side='left')
  out[ix]=np.vstack([np.zeros((1,3)),short-long])[pos]
 return out


def cumulative(frame,x):
 y=np.clip(frame.rv.to_numpy(float)/frame[BASE].to_numpy(float),.125,8.)-1
 outer=np.einsum('ni,nj->nij',x,x).reshape(len(x),9);xy=x*y[:,None]
 values=np.column_stack([outer,xy])
 return pd.DataFrame(values,columns=[f'q{i}' for i in range(9)]+[f'g{i}' for i in range(3)]).assign(tp=frame.tp.to_numpy())


def lookup(frame,dates):
 sums=frame.groupby('tp').sum().cumsum();pos=sums.index.searchsorted(dates,side='left')
 values=np.vstack([np.zeros((1,12)),sums.to_numpy()])[pos]
 return values[:,:9].reshape(-1,3,3),values[:,9:]


def regression(history,X,query,Q,k):
 table=cumulative(history,X);H,g=lookup(table,query.date)
 common=np.linalg.solve(H+17*np.eye(3)[None,:,:],g[:,:,None])[:,:,0]
 beta=np.zeros((len(query),3))
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  local=table.loc[history.ticker.to_numpy()==ticker]
  h,yg=lookup(local,query.iloc[ix].date)
  beta[ix]=np.linalg.solve(h+k*np.eye(3)[None,:,:],(yg+k*common[ix])[:,:,None])[:,:,0]
 B=np.clip(np.sum(Q*beta,axis=1),-np.log(2),np.log(2))
 return B,beta


@lru_cache(None)
def history(period):return normalize(states.source(ENDS[period]))


@lru_cache(None)
def design(period,h,n):return features(history(period),a.prior(period,h)['P22'],n)


def forecasts(period,h,n):
 base=a.prior(period,h)['P22'];x=design(period,h,n);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=regression(base,x,base,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  p[f'H{n}_{rule}']=p[BASE]*np.exp(B);out[rule]=p
 return out


def audit(n,benchmarks=True):
 a.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 binding.RULES[n]=RULES[n];binding.retained_baseline(n)
 a.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:a.old.benchmark_tables(n,rule)


if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='*',type=int,choices=RULES)
 parser.add_argument('--no-benchmarks',action='store_true');args=parser.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks)
