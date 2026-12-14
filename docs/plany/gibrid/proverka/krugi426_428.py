"""Independent K429–431 same-target revision/surprise and past-only projection."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked411',Path(__file__).with_name('krugi411_413.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (426,427,428)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


def paired(early,late):
 fields=['ticker','tp','date','rv',BASE]
 assert not early.duplicated(['ticker','tp']).any() and not late.duplicated(['ticker','tp']).any()
 p=early[fields].rename(columns={'tp':'u','date':'date_g','rv':'rv_g',BASE:'Fg'}).merge(late[fields].rename(columns={'tp':'u','date':'date_1','rv':'RV',BASE:'F1'}),on=['ticker','u'],how='inner',validate='one_to_one')
 p=p.loc[p.date_g.lt(p.date_1)&p.date_1.lt(p.u)].copy()
 np.testing.assert_allclose(p.rv_g,p.RV,rtol=1e-12,atol=1e-14)
 values=p[['Fg','F1','RV']].to_numpy();assert np.isfinite(values).all() and (values>0).all()
 p['R']=np.clip(np.log(p.F1/p.Fg),-2.,2.);p['S']=np.clip(np.log(p.RV/p.F1),-2.,2.)
 return p.sort_values(['u','ticker'],kind='stable').reset_index(drop=True)


def level_matrix(pairs,h,n,universe):
 assert n in (426,427,428);p=pairs.sort_values(['u','ticker'],kind='stable').copy();assert not p.duplicated(['ticker','u']).any()
 state={t:0. for t in universe};H={t:np.eye(2) for t in universe};rhs={t:np.zeros(2) for t in universe};alpha=1/np.sqrt(1+h);out=[]
 for u,block in p.groupby('u',sort=True):
  for row in block.itertuples(index=False):
   t=row.ticker;assert t in state
   if n==426:value=row.R
   elif n==427:value=row.S
   else:
    #Current X and S do not enter either normal equation until residual is frozen.
    coef=np.linalg.solve(H[t],rhs[t]);x=np.array([1.,row.R]);value=np.clip(row.S-float(np.dot(coef,x)),-2.,2.)
    H[t]=H[t]+np.outer(x,x);rhs[t]=rhs[t]+x*row.S
   state[t]=(1-alpha)*state[t]+alpha*value
  out.append([state[t] for t in universe])
 return pd.DataFrame(out,index=pd.DatetimeIndex(sorted(p.u.unique())),columns=list(universe),dtype=float)


@lru_cache(None)
def pairs(period,h):
 g=5 if h in (1,5) else 22;p=paired(old.stream(period,g),old.stream(period,1));assert p.u.le('2026-02-03').all()
 MANIFEST.append(dict(period=period,h=h,g=g,rows=len(p),min_u=str(p.u.min()),max_u=str(p.u.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()))
 return p


@lru_cache(None)
def history(period,h,n):
 require_gate(n);return level_matrix(pairs(period,h),h,n,old.old.bars.TICKERS)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.stream(period,h);x,date=old.query_features(base,history(period,h,n));fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=old.slopes.regression(fit,x,int(rule[1:]))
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
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/PAIRS{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/REVISION_SURPRISE_NUMERICS_{n}.csv',index=False)

def verify_source_dates():
 #Check every matched key BEFORE the pure valid-pair filter; no losses/models.
 cells=0
 for period in ('full','T2019','extended'):
  for h in (1,5,22):
   g=5 if h in (1,5) else 22
   a=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{g}.parquet',columns=['ticker','tp','date'])
   b=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h1.parquet',columns=['ticker','tp','date'])
   p=a.merge(b,on=['ticker','tp'],suffixes=('_g','_1'),validate='one_to_one')
   assert p.date_g.lt(p.date_1).all() and p.date_1.lt(p.tp).all()
   assert p.tp.le('2026-02-03').all();cells+=1
 print('PASS all matched input dates before filtering,all9 registered period/h cells',flush=True)


def contrast():
 require_gate(427);require_gate(428)
 tables=[]
 for n in (427,428):
  p=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');p['k']=p.pravilo.str.rsplit('_P',n=1).str[-1].astype(int)
  assert len(p)==36 and not p.duplicated(['period','h','k']).any()
  tables.append(p.set_index(['period','h','k']).m17.sort_index())
 pd.testing.assert_index_equal(tables[0].index,tables[1].index)
 own=(tables[1]-tables[0]).rename('delta').to_frame()
 saved=pd.read_csv(ROOT/'krug_428/CONTRAST.csv').set_index(['period','h','k']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);assert len(saved)==36
 np.testing.assert_allclose(own.delta,saved.delta,rtol=1e-12,atol=1e-14)
 own.reset_index().to_csv(ROOT/'proverka/CONTRAST426_428.csv',index=False)
 print('PASS428 minus427 M17 on all36 registered slices',flush=True)
 verify_source_dates()


if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
 if 427 in APPROVED and 428 in APPROVED:contrast()
