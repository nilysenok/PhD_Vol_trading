"""Independent K405–407 central-bar weighted local dispersion response."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('krugi375_377');prior=load('krugi396_398');slopes=load('krugi165_167')
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (402,403,404)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


def local_difference(v):
 v=np.asarray(v,float);assert v.ndim==2 and v.shape[1]==51 and np.isfinite(v).all()
 absolute=np.abs(v);index=np.arange(3,48)
 before=np.median(absolute[:,index[:,None]+np.array([-3,-2,-1])],axis=2)
 after=np.median(absolute[:,index[:,None]+np.array([1,2,3])],axis=2)
 den=before+after
 return np.divide(after-before,den,out=np.zeros(before.shape),where=den>0)


def response(r,m,n):
 r=np.asarray(r,float);m=np.asarray(m,float);assert r.shape==m.shape and r.ndim==2 and r.shape[1]==51 and np.isfinite(r).all() and np.isfinite(m).all()
 D=local_difference(m if n==403 else r)
 if n==404:D=D[:,(np.arange(45)+22)%45]
 else:assert n in (402,403)
 center=r[:,3:48];weight=center*center;total=weight.sum(axis=1)
 weight=np.divide(weight,total[:,None],out=np.zeros(weight.shape),where=total[:,None]>0)
 return np.column_stack([np.sum(weight*D*(center<0),axis=1),np.sum(weight*D*(center>0),axis=1),np.sum(weight*np.abs(D),axis=1)])


def daily(frame,n,universe=old.bars.TICKERS):
 assert not frame.duplicated(['ticker','timestamp']).any();table=frame.pivot(index='timestamp',columns='ticker',values='r').reindex(columns=list(universe)).sort_index()
 minutes=(table.index-table.index.normalize()).total_seconds()/60;assert np.isin(minutes,np.arange(600,1101,10)).all()
 total=table.sum(axis=1);count=table.notna().sum(axis=1);blocks=[]
 for ticker in universe:
  own=table[ticker];others=count-own.notna().astype(int);market=((total-own.fillna(0.))/others).where(others.ge(12));grids=[]
  for v in (own,market):
   p=pd.DataFrame({'timestamp':v.index,'v':v.to_numpy()});p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;grids.append(p.pivot(index='date',columns='minute',values='v').reindex(columns=np.arange(600,1101,10)).sort_index())
  good=np.isfinite(grids[0].to_numpy()).all(axis=1)&np.isfinite(grids[1].to_numpy()).all(axis=1);r,m=(g.loc[good] for g in grids)
  q=response(r.to_numpy(),m.to_numpy(),n);block=pd.DataFrame(q,columns=['x1','x2','x3']);block['date']=r.index.to_numpy();block['ticker']=ticker;blocks.append(block)
 return pd.concat(blocks,ignore_index=True)


@lru_cache(None)
def history(period,n):
 require_gate(n);return prior.centered(daily(old.raw(period),n))


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.frozen(period,h);x,date=old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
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
 channels(n);pd.DataFrame(old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/LOCAL_REACTION_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
