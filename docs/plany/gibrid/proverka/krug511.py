"""Independent K514 signed-market projections and kink-memory mixtures."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
previous=load('krug507');bars=load('krugi375_377');source=previous.source
metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES=('P5','P22','P63');metrics.old.RULES[511]=RULES
APPROVED=False;MANIFEST=[];NUMERICAL=[]
def gate():assert APPROVED,'Wait for explicit root permission after synthetic tests'

def shares(r):
 r=np.ascontiguousarray(r,dtype=float);assert r.ndim==2 and r.shape[1]==17 and len(r)>=24 and np.isfinite(r).all();energy=np.sum(r*r,axis=0)
 if np.any(energy<=0):return None
 market=np.column_stack([np.mean(np.delete(r,j,axis=1),axis=1) for j in range(17)])
 def projection(direction):
  norm=np.sum(direction*direction,axis=0);cross=np.sum(r*direction,axis=0);den=energy*norm
  return np.clip(np.divide(cross*cross,den,out=np.zeros(17),where=den>0),0.,1.)
 s=projection(market);minus=projection(np.minimum(market,0));plus=projection(np.maximum(market,0));kappa=np.clip(minus+plus-s,0.,1.-s)
 return np.column_stack([s,minus,plus,kappa])

def daily(frame):
 assert not frame.duplicated(['ticker','timestamp']).any() and np.isfinite(frame.r).all();minutes=(frame.timestamp-frame.timestamp.dt.normalize()).dt.total_seconds()/60;assert np.isin(minutes,np.arange(600,1101,10)).all()
 grid=frame.pivot(index='timestamp',columns='ticker',values='r').reindex(columns=list(bars.bars.TICKERS)).sort_index().dropna();parts=[]
 for date,p in grid.groupby(grid.index.normalize(),sort=True):
  if len(p)<24:continue
  s=shares(p.to_numpy())
  if s is None:continue
  parts.append(pd.DataFrame({'ticker':bars.bars.TICKERS,'date':date,'s':s[:,0],'minus':s[:,1],'plus':s[:,2],'kappa':s[:,3]}))
 return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['ticker','date','s','minus','plus','kappa'])

def decompose(share,rv):
 assert not share.duplicated(['ticker','date']).any() and not rv.duplicated(['ticker','date']).any();p=share.merge(rv[['ticker','date','rv']],on=['ticker','date'],how='left',validate='one_to_one');p=p.loc[np.isfinite(p.rv)&p.rv.gt(0)].copy()
 for col in ('s','minus','plus','kappa'):assert np.isfinite(p[col]).all() and p[col].between(0,1).all()
 assert (p.kappa<=1-p.s).all()
 return p.sort_values(['ticker','date']).reset_index(drop=True)

def estimate(rv,s,minus,kappa,h):
 rv,s,minus,kappa=[np.asarray(x,float) for x in (rv,s,minus,kappa)]
 assert all(x.shape==(252,) and np.isfinite(x).all() for x in (rv,s,minus,kappa));assert (rv>0).all() and ((s>=0)&(s<=1)).all() and ((minus>=0)&(minus<=1)).all() and ((kappa>=0)&(kappa<=1-s)).all()
 w=previous.weights(h);z=w*w/np.sum(w*w)
 v=np.array([np.sum(z*(rv*minus))+np.sum(w*(rv*(1-minus))),np.sum(z*(rv*kappa))+np.sum(w*(rv*(1-kappa))),np.sum(z*(rv*s))+np.mean(rv*kappa)+np.sum(w*(rv*(1-s-kappa)))])
 assert np.isfinite(v).all() and (v>0).all();return v

def levels(history,query,U,h):
 X=np.repeat(np.asarray(U,float)[:,None],3,axis=1);ready=np.zeros(len(query),bool);observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=history.loc[history.ticker.eq(ticker)].sort_values('date');v=p[['rv','s','minus','kappa']].to_numpy();pos=p.date.searchsorted(query.iloc[ix].date,side='left')
  for i,end in zip(ix,pos):
   if end<252:continue
   X[i]=estimate(*v[end-252:end][::-1].T,h);ready[i]=True;observed[i]=p.date.iloc[end-1].to_datetime64()
 valid=~pd.isna(observed);assert (observed[valid]<query.date.to_numpy()[valid]).all();return X,ready,observed

@lru_cache(None)
def history(period):
 gate();share=daily(bars.raw(period));end=pd.Timestamp(previous.ENDS[period]);rv=pd.read_parquet(previous.labels.LABEL_PATH,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',end)])
 assert rv.date.ge('2014-01-01').all() and rv.date.le(end).all() and rv.ticker.nunique()==17;p=decompose(share,rv);MANIFEST.append(dict(period=period,rv_rows=len(rv),share_rows=len(share),admitted=len(p),min_date=str(p.date.min()),max_date=str(p.date.max()),sha256_rv=hashlib.sha256(pd.util.hash_pandas_object(rv,index=False).to_numpy().tobytes()).hexdigest(),sha256_history=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()));return p

@lru_cache(None)
def forecasts(period,h,n=511):
 gate();assert n==511;base=source.stream(period,h);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready,observed=levels(history(period),base,U,h);out={}
 for j,rule in enumerate(RULES):
  p=base.copy();F,B,beta=previous.prediction(base,X,ready,j);p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=observed;p[f'H511_{rule}']=F
  saved=pd.read_parquet(DATA/f'krug_511/H511_{rule}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',f'H511_{rule}'):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'source_date' in saved:np.testing.assert_array_equal(observed,saved.source_date.to_numpy())
  if 'ready' in saved:np.testing.assert_array_equal(ready,saved.ready.to_numpy())
  np.testing.assert_array_equal(F[~ready],base[BASE].to_numpy()[~ready]);NUMERICAL.append(dict(period=period,h=h,rule=rule,rows=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[f'H511_{rule}']).max())));out[rule]=p
 return out

def channels():
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_511/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14);print('511 CHANNELS PASS',flush=True)

def audit():
 gate();metrics.audit(511,predict=forecasts,rules=RULES,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[511]=RULES;core.binding.retained_baseline(511);metrics.old.rmse_comparison(511)
 for rule in RULES:metrics.old.benchmark_tables(511,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUTS511_AUDIT.csv',index=False);pd.DataFrame(bars.MANIFEST).to_csv(ROOT/'proverka/BAR511_INPUT_AUDIT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/ENERGY_NUMERICS_511.csv',index=False)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--approved',action='store_true');args=q.parse_args();APPROVED=args.approved;audit()
