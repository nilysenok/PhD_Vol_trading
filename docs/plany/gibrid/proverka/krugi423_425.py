"""Independent K426–428 directed-network negative controls."""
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
RULES={n:('P5','P22','P63') for n in (423,424,425)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


state_source=load('krugi66_71')


def directed(window,h):
 assert window.shape==(252,17) and 0<h<252
 later=window[h:].copy();earlier=window[:-h].copy();vary_later=np.ptp(later,axis=0)>0;vary_earlier=np.ptp(earlier,axis=0)>0;later-=later.mean(axis=0);earlier-=earlier.mean(axis=0)
 numerator=np.einsum('ti,tj->ij',later,earlier)
 denominator=np.sqrt(np.einsum('ti,ti->i',later,later)[:,None]*np.einsum('ti,ti->i',earlier,earlier)[None,:])
 out=np.divide(numerator,denominator,out=np.zeros((17,17)),where=(denominator>0)&vary_later[:,None]&vary_earlier[None,:]);np.fill_diagonal(out,0.)
 return out


def weight_control(W,n,universe):
 if n==423:return np.zeros_like(W)
 if n==424:return W.T.copy()
 assert n==425
 out=np.zeros_like(W)
 for i,ticker in enumerate(universe):
  others=sorted((j for j in range(17) if j!=i),key=lambda j:universe[j])
  for pos,j in enumerate(others):out[i,others[(pos+8)%16]]=W[i,j]
 return out


def neighbors(W,e):
 positive=np.maximum(W,0);negative=np.maximum(-W,0)
 def weighted(weights):
  den=weights.sum(axis=1);num=np.einsum('ij,j->i',weights,e)
  return np.divide(num,den,out=np.zeros(17),where=den>1e-12)
 return np.column_stack([weighted(positive),weighted(negative),e])


def normalized(raw,universe):
 p=raw.loc[raw.date.ge('2014-01-01')&raw.date.ne('2015-01-20')]
 table=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=list(universe)).sort_index()
 valid=np.isfinite(table).all(axis=1)&table.gt(0).all(axis=1);table=table.loc[valid]
 prior=table.shift().rolling(22,min_periods=22).median();y=np.log(table/prior).dropna();e=y.sub(y.median(axis=1),axis=0)
 return table,y,e


@lru_cache(None)
def panel(period):
 p=state_source.source(old.bars.ENDS[period]);table,y,e=normalized(p,old.bars.TICKERS)
 MANIFEST.append(dict(period=period,complete_dates=len(table),usable_y=len(y),first_y=str(y.index.min()),last=str(y.index.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(e,index=True).to_numpy().tobytes()).hexdigest()))
 return y,e


def daily(e,h,n,universe):
 values=np.ascontiguousarray(e.to_numpy());blocks=[]
 for j in range(252,len(e)):
  W=directed(values[j-252:j],h);W=weight_control(W,n,universe);channels=neighbors(W,values[j])
  block=pd.DataFrame(channels,columns=['x1','x2','x3']);block['date']=e.index[j];block['ticker']=list(universe);blocks.append(block)
 return pd.concat(blocks,ignore_index=True) if blocks else pd.DataFrame(columns=['ticker','date','x1','x2','x3'])


@lru_cache(None)
def history(period,h,n):
 require_gate(n);_,e=panel(period);return daily(e,h,n,old.bars.TICKERS)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.frozen(period,h);x,date=old.features(base,history(period,h,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  reference=pd.read_parquet(DATA/f'krug_422/H422_{rule}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(saved.x3,reference.x3,check_names=False,check_exact=True)
  pd.testing.assert_series_equal(saved.source_date,reference.source_date,check_names=False,check_exact=True)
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


def contrast(n):
 control=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');reference=pd.read_csv(ROOT/'krug_422/REZ.csv');saved=pd.read_csv(ROOT/f'krug_{n}/CONTRAST.csv')
 assert len(saved)==36 and not saved.duplicated(['period','h','k']).any()
 for row in saved.itertuples(index=False):
  a=reference.loc[reference.period.eq(row.period)&reference.h.eq(row.h)&reference.pravilo.eq(f'H422_P{row.k}')]
  b=control.loc[control.period.eq(row.period)&control.h.eq(row.h)&control.pravilo.eq(f'H{n}_P{row.k}')]
  assert len(a)==len(b)==1
  np.testing.assert_allclose(row.delta,a.m17.iloc[0]-b.m17.iloc[0],rtol=1e-12,atol=1e-14)
 print('PASS CONTRAST 422 minus control, all36 registered rows',n,flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);contrast(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/STATE{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/NETWORK_CONTROL_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
