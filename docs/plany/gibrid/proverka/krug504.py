"""Independent K507 late diffusion, decay and response direction constraints."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi375_377');source=load('krugi411_413');metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES=('P5','P22','P63');metrics.old.RULES[504]=RULES
APPROVED=False;NUMERICAL=[]
def require_gate():assert APPROVED,'Wait for explicit parent admission after synthetic tests'

def day_features(r):
 r=np.ascontiguousarray(r,dtype=float);assert r.ndim==2 and r.shape[1]==17 and len(r)>=24 and np.isfinite(r).all()
 energy=np.sum(r*r,axis=0)
 if np.any(energy<=0):return None
 q=(r*r)/energy[None,:];m=np.column_stack([np.mean(np.delete(q,i,axis=1),axis=1) for i in range(17)]);half=len(r)//2
 early=np.maximum(0.,np.sum((q-m)[:half],axis=0));late=np.maximum(0.,np.sum((m-q)[-6:],axis=0));delay=np.maximum(0.,np.sum(m[:-1]*q[1:]-q[:-1]*m[1:],axis=0))
 return np.column_stack([early,late,delay])

def daily(frame):
 assert not frame.duplicated(['ticker','timestamp']).any() and np.isfinite(frame.r).all();minutes=(frame.timestamp-frame.timestamp.dt.normalize()).dt.total_seconds()/60;assert np.isin(minutes,np.arange(600,1101,10)).all()
 grid=frame.pivot(index='timestamp',columns='ticker',values='r').reindex(columns=list(old.bars.TICKERS)).sort_index().dropna();parts=[]
 for date,p in grid.groupby(grid.index.normalize(),sort=True):
  if len(p)<24:continue
  values=day_features(p.to_numpy())
  if values is None:continue
  block=pd.DataFrame(values,columns=['x1','x2','x3']);block['ticker']=old.bars.TICKERS;block['date']=date;parts.append(block)
 return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['ticker','date','x1','x2','x3'])

def features(query,days):
 out=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=days.loc[days.ticker.eq(ticker)].sort_values('date');pos=p.date.searchsorted(query.iloc[ix].date,side='left');valid=pos>0;rows=ix[valid]
  if len(rows):out[rows]=p[['x1','x2','x3']].to_numpy()[pos[valid]-1];observed[rows]=p.date.to_numpy()[pos[valid]-1]
 valid=~pd.isna(observed);assert (observed[valid]<query.date.to_numpy()[valid]).all();return out,observed

def slopes(frame,X,j):
 x=np.asarray(X[:,j],float);y=frame.rv.to_numpy()/frame[BASE].to_numpy()-1;H=x*x;g=x*y
 totals=pd.DataFrame({'H':H,'g':g,'tp':frame.tp.to_numpy()}).groupby('tp').sum().cumsum();pos=totals.index.searchsorted(frame.date,side='left');common=np.vstack([np.zeros((1,2)),totals[['H','g']].to_numpy()])[pos];global_b=common[:,1]/(17+common[:,0]);u=np.zeros(len(frame))
 for ticker,ix in frame.groupby('ticker',sort=False).indices.items():
  ordered=np.asarray(ix)[np.argsort(frame.tp.to_numpy()[ix],kind='stable')];p=np.searchsorted(frame.tp.to_numpy()[ordered],frame.date.to_numpy()[ix],side='left');histH=np.r_[0.,np.cumsum(H[ordered])];histg=np.r_[0.,np.cumsum(g[ordered])]
  u[ix]=(histg[p]+17*global_b[ix])/(17+histH[p])
 coefficient=np.clip(u,-.5,0.) if j==0 else np.maximum(0.,u);beta=np.zeros_like(X);beta[:,j]=coefficient;factor=1+coefficient*x;assert np.isfinite(factor).all() and (factor>0).all()
 forecast=frame[BASE].to_numpy()*factor;B=np.log(forecast/frame[BASE].to_numpy());return forecast,B,beta

@lru_cache(None)
def history(period):
 require_gate();return daily(old.raw(period))

@lru_cache(None)
def forecasts(period,h,n=504):
 require_gate();assert n==504;base=source.stream(period,h);x,date=features(base,history(period));out={}
 for j,rule in enumerate(RULES):
  p=base.copy();F,B,beta=slopes(base,x,j);p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date;p[f'H504_{rule}']=F
  saved=pd.read_parquet(DATA/f'krug_504/H504_{rule}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',f'H504_{rule}'):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'source_date' in saved:np.testing.assert_array_equal(date,saved.source_date.to_numpy())
  NUMERICAL.append(dict(period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[f'H504_{rule}']).max())))
  out[rule]=p
 return out

def channels():
 saved=pd.read_csv(ROOT/'deep_504/CHANNELS.csv');hasrule='rule' in saved;rows=[]
 for h in (1,5,22):
  allp=forecasts('T2019',h)
  for rule in RULES if hasrule else ('P22',):
   p=allp[rule]
   for j in (1,2,3):
    row=dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean()))
    if hasrule:row['rule']='H504_'+rule
    rows.append(row)
 keys=['h','rule','channel'] if hasrule else ['h','channel'];own=pd.DataFrame(rows).set_index(keys).sort_index();other=saved.set_index(keys).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own[['mean_x','mean_abs']],other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14);print('PASS CHANNELS504',len(rows),flush=True)

def audit():
 require_gate();metrics.audit(504,predict=forecasts,rules=RULES,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[504]=RULES;core.binding.retained_baseline(504);metrics.old.rmse_comparison(504)
 for rule in RULES:metrics.old.benchmark_tables(504,rule)
 channels();pd.DataFrame(old.MANIFEST).to_csv(ROOT/'proverka/BAR504_INPUT_AUDIT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/DIFFUSION_NUMERICS_504.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--approved',action='store_true');args=p.parse_args();APPROVED=args.approved;audit()
