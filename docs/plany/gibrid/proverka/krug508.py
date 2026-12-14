"""Independent K511/K510 common/local risk profiles. No fitted outcome coefficients.
Real sources and forecast comparison require explicit root readiness.
"""
from pathlib import Path
from functools import lru_cache
import importlib.util,hashlib,json
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base_source=load('krugi411_413');states=load('krugi66_71');bars=load('krugi111_113')
metrics,core,ROOT,DATA,BASE=base_source.metrics,base_source.core,base_source.ROOT,base_source.DATA,base_source.BASE
RULES={508:('P5','P22','P63')};metrics.old.RULES.update(RULES)
APPROVED=False;MANIFEST=[];NUMERICAL=[]

def gate():assert APPROVED and (ROOT/'krug_508/REZ.csv').is_file() and (ROOT/'deep_508/CHANNELS.csv').is_file(),'Wait root readiness'

def kernel(h):
 t=np.arange(252,dtype=float)+.5;w=1/((h+t)*t**.6);w/=w.sum();z=w*w;z/=z.sum();return w,z

def joint_history(raw,universe):
 assert not raw.duplicated(['ticker','date']).any();p=raw.loc[raw.date.ge('2014-01-01')&raw.ticker.isin(universe)]
 matrix=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=list(universe)).sort_index();values=matrix.to_numpy();good=np.isfinite(values).all(axis=1)&(values>0).all(axis=1)
 return matrix.loc[good]

def components(values):
 values=np.asarray(values,float);assert values.ndim==2 and values.shape[1]==17 and np.isfinite(values).all() and (values>0).all()
 M=np.column_stack([np.median(np.delete(values,j,axis=1),axis=1) for j in range(17)]);R=values/M
 return M,R

def profile(M,R,h):
 """Rows newest to oldest; no use of forecast-period outcomes."""
 M=np.asarray(M,float);R=np.asarray(R,float);assert M.shape==R.shape==(252,17)
 w,z=kernel(h);wm=np.sum(w[:,None]*M,axis=0);ar=R.mean(axis=0);am=M.mean(axis=0);wr=np.sum(w[:,None]*R,axis=0)
 zm=np.sum(z[:,None]*M,axis=0);zr=np.sum(z[:,None]*R,axis=0);zmr=np.sum(z[:,None]*(M*R),axis=0)
 V=np.column_stack([wm*ar,am*wr,wm*ar*zmr/(zm*zr)]);assert np.isfinite(V).all() and (V>0).all();return V

def features(query,matrix,h):
 M,R=components(matrix.to_numpy());dates=matrix.index;out=np.empty((len(query),3));mature=np.zeros(len(query),bool)
 U=(query.w*query.f_harj+(1-query.w)*query.L).to_numpy();out[:]=U[:,None]
 col={t:i for i,t in enumerate(matrix.columns)}
 for date,rows in query.groupby('date',sort=False).indices.items():
  k=dates.searchsorted(date,side='left')
  if k<252:continue
  rows=np.asarray(rows);v=profile(M[k-252:k][::-1],R[k-252:k][::-1],h);indices=[col[t] for t in query.iloc[rows].ticker];out[rows]=v[indices];mature[rows]=True
 return out,mature

def prediction(frame,V,j,mature):
 U=(frame.w*frame.f_harj+(1-frame.w)*frame.L).to_numpy();F=frame.C.to_numpy()*(frame.M.to_numpy()*(.75*U+.25*V[:,j])+frame.D.to_numpy());F=np.where(mature,F,frame[BASE].to_numpy());B=np.log(F/frame[BASE].to_numpy())
 beta=np.zeros_like(V);beta[:,j]=.25*frame.C.to_numpy()*frame.M.to_numpy();assert np.isfinite(F).all() and (F>0).all();return F,B,beta

@lru_cache(None)
def source(period):
 gate();end=pd.Timestamp(bars.ENDS[period]);raw=pd.read_parquet(states.prev.PRICE,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',end)])
 assert raw.date.ge('2014-01-01').all() and raw.date.le(end).all();matrix=joint_history(raw,bars.TICKERS)
 MANIFEST.append(dict(period=period,source=str(states.prev.PRICE),raw_rows=len(raw),complete_dates=len(matrix),first=str(matrix.index.min()),last=str(matrix.index.max()),sha256_raw=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest(),sha256_joint=hashlib.sha256(pd.util.hash_pandas_object(matrix,index=True).to_numpy().tobytes()).hexdigest()))
 print('508 joint17 source PASS',period,len(matrix),flush=True);return matrix

@lru_cache(None)
def forecasts(period,h,n=508):
 gate();assert n==508;base=base_source.stream(period,h);V,mature=features(base,source(period),h);out={}
 for rule,j in zip(RULES[508],range(3)):
  F,B,beta=prediction(base,V,j,mature);p=base.copy();p[['x1','x2','x3']]=V;p[['b1','b2','b3']]=beta;p['B']=B;name=f'H508_{rule}';p[name]=F
  saved=pd.read_parquet(DATA/f'krug_508/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(period=period,h=h,rule=rule,rows=len(p),cold=int((~mature).sum()),max_V=float(abs(V-saved[['x1','x2','x3']].to_numpy()).max()),max_F=float(abs(F-saved[name]).max())))
  out[rule]=p
 return out

def channels():
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/'deep_508/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('508 P22 CHANNELS PASS',flush=True)

def audit():
 gate();metrics.audit(508,predict=forecasts,rules=RULES[508],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[508]=RULES[508];core.binding.retained_baseline(508);metrics.old.rmse_comparison(508)
 for rule in RULES[508]:metrics.old.benchmark_tables(508,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUT_508_INDEPENDENT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_508_INDEPENDENT.csv',index=False)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--root-approved',action='store_true');args=q.parse_args();APPROVED=args.root_approved;audit()
