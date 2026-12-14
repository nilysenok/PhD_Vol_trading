"""Independent K465–467: frozen sector geometry across disjoint windows."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
previous=load('krugi459_461');source=previous.base_source
metrics,core,ROOT,DATA,BASE=previous.metrics,previous.core,previous.ROOT,previous.DATA,previous.BASE
RULES={n:('P5','P22','P63') for n in (462,463,464)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def train(H):
 H=np.ascontiguousarray(H,dtype=float);assert H.shape==(63,9) and np.isfinite(H).all()
 A=H[:,7];AA=np.sum(A*A)
 if AA==0:return None
 loading=np.array([np.sum(A*H[:,j])/AA for j in range(9)])
 R=H-A[:,None]*loading;X=R[:,:7];Y=R[:,8];S=np.r_[np.sqrt(np.mean(X*X,axis=0)),np.sqrt(np.mean(Y*Y))]
 if np.any(S==0):return None
 Z=R[:,:7]/S[:7];u=R[:,8]/S[7]
 matrix=np.einsum('ti,tj->ij',Z,Z)+np.eye(7);rhs=np.einsum('ti,t->i',Z,u);b=np.linalg.solve(matrix,rhs)
 return loading,S,b

def apply(H,parameters):
 H=np.ascontiguousarray(H,dtype=float);assert H.ndim==2 and H.shape[1]==9 and np.isfinite(H).all()
 loading,S,b=parameters;R=H-H[:,7,None]*loading;Z=R[:,:7]/S[:7];u=R[:,8]/S[7];f=np.einsum('ij,j->i',Z,b);e=u-f;diagonal=np.sum((Z*b)**2,axis=1)
 return f,e,diagonal,u

def mechanisms(f,e,diagonal,n):
 cross=2*f*e
 if n==462:return np.column_stack([f*f,e*e,cross])
 if n==463:return np.column_stack([np.maximum(f,0)**2,np.minimum(f,0)**2,f*f-diagonal])
 assert n==464;return np.column_stack([e*e,np.maximum(cross,0),np.minimum(cross,0)])

def projection(H,h,n):
 H=np.ascontiguousarray(H,dtype=float);assert H.shape==(63+h,9) and h in (1,5,22) and n in RULES
 parameters=train(H[:63])
 if parameters is None:return np.zeros(3)
 f,e,diagonal,u=apply(H,parameters);V=mechanisms(f,e,diagonal,n);D=V[63:].mean(axis=0)-V[:63].mean(axis=0)
 return D/(1+abs(D))

def query_features(query,panels,h,n):
 x=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  p=panels[ticker];values=np.ascontiguousarray(p.to_numpy());position=p.index.searchsorted(query.iloc[ix].date,side='left')
  for i,pos in zip(ix,position):
   if pos<63+h:continue
   last=p.index[pos-1];observed[i]=last.to_datetime64();assert last<query.date.iloc[i]
   if (query.date.iloc[i]-last).days>7:continue
   x[i]=projection(values[pos-63-h:pos],h,n)
 return x,observed

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,date=query_features(base,previous.panels(period),h,n);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=source.slopes.regression(fit,x,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(previous.MANIFEST).to_csv(ROOT/f'proverka/SECTOR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame(previous.old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/SPLIT_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
