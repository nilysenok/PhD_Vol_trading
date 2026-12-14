"""Independent K393–395 frequency/severity paths, fixed k22/common normal0."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked387',Path(__file__).with_name('krugi387_389.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (390,391,392)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]


def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file(),'Wait for individual published REZ'


def paths(p,rule):
 C=p.normal0.to_numpy();p0=p.prob0.to_numpy();s0=p.sizeJ0.to_numpy();prob=p.prob.to_numpy();size=p.sizeJ.to_numpy()
 T0=C+p0*s0;T1=T0.copy();T2=C+prob*s0 if rule in ('P5','P22') else T0.copy()
 if rule=='P5':T3=T2.copy()
 elif rule=='P22':T3=C+prob*size
 elif rule=='P63':T3=C+p0*size
 else:raise ValueError(rule)
 T=np.column_stack([T0,T1,T2,T3]);assert np.isfinite(T).all() and (T>0).all()
 x=np.log(T[:,1:]/T[:,:-1]);same=T3==T0;x[same,2]=-(x[same,0]+x[same,1])
 np.testing.assert_array_equal(x[same].sum(axis=1),0.)
 direct=np.log(T3/T0);np.testing.assert_allclose(x.sum(axis=1),direct,rtol=1e-12,atol=1e-14)
 return x,np.clip(direct,-np.log(2),np.log(2)),T


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.frozen(period,h).copy();stored=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],stored[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],stored[col],rtol=1e-12,atol=1e-14);base[col]=stored[col].to_numpy()
 base['phase'],date=old.phase_state(base,h,old.phase_history(period,n-3))
 end=max(base.date.max(),base.tp.max());assert end<=pd.Timestamp('2026-02-03');raw=old.label_source(end)
 linked=base[['ticker','tp','rv']].merge(raw.rename(columns={'date':'tp','rv':'raw_rv'}),on=['ticker','tp'],how='left',validate='one_to_one')
 np.testing.assert_allclose(linked.rv,linked.raw_rv,rtol=1e-12,atol=1e-14);jump=linked.jump.to_numpy();assert np.isfinite(jump).all() and (jump>=0).all() and (jump<=base.rv).all()
 groups,conditional,unconditional=old.mechanisms(base,jump,n-3,22,raw)
 base[['gC','gP','gS']]=np.column_stack(groups);base[['normal','prob','sizeJ']]=np.column_stack(conditional);base[['normal0','prob0','sizeJ0']]=np.column_stack(unconditional)
 #Prior round P22 also used exactly k22. It is a reference check, never an input.
 prior=pd.read_parquet(DATA/f'krug_{n-3}/H{n-3}_P22_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],prior[['ticker','date','tp','rv']],check_exact=True)
 np.testing.assert_array_equal(base.phase,prior.gC)
 for col in ('gP','gS'):np.testing.assert_array_equal(base.phase,prior[col])
 pd.testing.assert_series_equal(pd.Series(date),prior.source_date,check_names=False,check_exact=True)
 for col in ('normal','prob','sizeJ','normal0','prob0','sizeJ0','gC','gP','gS'):np.testing.assert_allclose(base[col],prior[col],rtol=1e-12,atol=1e-14)
 out={}
 for rule in RULES[n]:
  p=base.copy();x,p['B'],T=paths(p,rule);p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=1.;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True);np.testing.assert_array_equal(p.phase,saved.gC)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),minimum_T=float(T.min()),same_T_count=int((T[:,3]==T[:,0]).sum()),rows=len(p)))
  out[rule]=p
 return out


def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: fixed b1,mean|x|=mean|x*b|,x1 zero,all3h PASS',flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','normal','prob','sizeJ','normal0','prob0','sizeJ0','B','gC','gP','gS'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/JUMP_ONLY_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
