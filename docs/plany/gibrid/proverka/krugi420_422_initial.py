"""Independent K423–425 independent continuous positive/negative/directed networks."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi375_377');slopes=load('krugi165_167');state66=load('krugi66_71')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (420,421,422)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


def normalized(raw,universe):
 p=raw.loc[raw.date.ge('2014-01-01')&raw.date.ne('2015-01-20'),['ticker','date','rv']].copy()
 assert not p.duplicated(['ticker','date']).any()
 p.loc[~np.isfinite(p.rv)|p.rv.le(0),'rv']=np.nan
 panel=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=list(universe)).sort_index().dropna()
 median=panel.shift().rolling(22,min_periods=22).median();Y=np.log(panel/median).dropna()
 E=Y.sub(Y.median(axis=1),axis=0)
 return Y,E

def pearson(left,right):
 left=np.ascontiguousarray(left,dtype=float);right=np.ascontiguousarray(right,dtype=float);assert left.shape==right.shape and left.ndim==2
 L=left-left.mean(axis=0);R=right-right.mean(axis=0)
 den=np.sqrt(np.outer(np.sum(L*L,axis=0),np.sum(R*R,axis=0)))
 finite=(np.ptp(left,axis=0)>0)[:,None]&(np.ptp(right,axis=0)>0)[None,:]
 return np.divide(L.T@R,den,out=np.zeros(den.shape),where=(den>0)&finite)

def weights(Y,E,position,h,n):
 assert position>=252 and 0<h<252
 if n in (420,421):
  window=Y[position-252:position];R=pearson(window,window)
  if n==420:W=R.copy()
  else:
   P=np.linalg.inv(R+(17/252)*np.eye(R.shape[0]));diagonal=np.diag(P);assert (diagonal>0).all()
   W=-P/np.sqrt(np.outer(diagonal,diagonal))
 else:
  assert n==422;window=E[position-252:position];W=pearson(window[h:],window[:-h])
 np.fill_diagonal(W,0.);return W

def signal(W,vector):
 positive=np.maximum(W,0.);negative=np.maximum(-W,0.);channels=[]
 for group in (positive,negative):
  total=group.sum(axis=1);channels.append(np.divide(group@vector,total,out=np.zeros(len(vector)),where=total>1e-12))
 return np.column_stack([*channels,vector])

def daily(Y,E,h,n):
 assert Y.index.equals(E.index) and Y.columns.equals(E.columns)
 y=np.ascontiguousarray(Y.to_numpy());e=np.ascontiguousarray(E.to_numpy());rows=[]
 for position in range(252,len(Y)):
  x=signal(weights(y,e,position,h,n),e[position])
  rows.append(pd.DataFrame({'ticker':Y.columns,'date':Y.index[position],'x1':x[:,0],'x2':x[:,1],'x3':x[:,2]}))
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['ticker','date','x1','x2','x3'])

@lru_cache(None)
def raw(period):
 end=old.bars.ENDS[period]
 p=pd.read_parquet(state66.prev.PRICE,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(end))])
 assert p.date.between('2014-01-01',end).all()
 MANIFEST.append(dict(period=period,kind='state66_rv',rows=len(p),min_date=str(p.date.min()),max_date=str(p.date.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()))
 return normalized(p,old.bars.TICKERS)

@lru_cache(None)
def daily_history(period,h,n):
 Y,E=raw(period);return daily(Y,E,h,n)

@lru_cache(None)
def stream(period,h):
 p=old.old.frozen(period,h).copy();path=DATA/f'krug_152/{BASE}_{period}_h{h}.parquet';frozen=pd.read_parquet(path)
 pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(p[col],frozen[col],rtol=1e-12,atol=1e-14);p[col]=frozen[col].to_numpy()
 assert p.tp.le('2026-02-03').all()
 MANIFEST.append(dict(period=period,h=h,rows=len(p),min_tp=str(p.tp.min()),max_tp=str(p.tp.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(p[['ticker','date','tp','rv',BASE]],index=False).to_numpy().tobytes()).hexdigest()))
 return p


@lru_cache(None)
def history(period,h,n):
 require_gate(n);return daily_history(period,h if n==422 else 1,n)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=stream(period,h);x,date=old.features(base,history(period,h,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]))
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
 channels(n)
 pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/STREAM{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/NETWORK_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
