"""Independent K512 horizon-lag increment amplitudes; no executor imports."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
source=load('krugi411_413');states=load('krugi66_71')
metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES=('P5','P22','P63');metrics.old.RULES[509]=RULES
APPROVED=False;MANIFEST=[];NUMERICAL=[]
def require_gate():assert APPROVED and (ROOT/'krug_509/REZ.csv').is_file(),'Wait for individual parent signal'

def weights(h):
 assert 0<h<126;t=np.arange(252,dtype=float)+.5;w=1/((h+t)*t**.6);return (w/w.sum())[::-1]

def levels(rv,h):
 rv=np.asarray(rv,float);assert rv.shape==(252,) and np.isfinite(rv).all() and (rv>0).all();log=np.log(rv);m=float(np.sum(weights(h)*log));d=log[h:]-log[:-h];assert len(d)==252-h
 late,early=d[h:],d[:-h];assert len(late)==len(early)==252-2*h
 median=np.median(d);mad=np.median(abs(d-median));v1=.5*(mad/.6744897501960817)**2;v2=np.pi/2*np.mean(abs(late*early));z=np.where(late*early>0,np.sign(late)*np.minimum(abs(late),abs(early)),0.)
 V=np.array([np.exp(m+v1/2),np.exp(m+v2/2),np.exp(m)*np.mean(np.exp(z))]);assert np.isfinite(V).all() and (V>0).all();return V

def eligible(raw):
 assert not raw.duplicated(['ticker','date']).any();valid=np.isfinite(raw.rv)&raw.rv.gt(0)&np.isfinite(raw.jump)&raw.jump.ge(0)&raw.jump.le(raw.rv);return raw.loc[valid].sort_values(['ticker','date']).reset_index(drop=True)

def activity(query,raw,h,U):
 history=eligible(raw);V=np.repeat(np.asarray(U,float)[:,None],3,axis=1);observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');warm=np.zeros(len(query),dtype=bool)
 for paper,ix in query.groupby('ticker',sort=False).indices.items():
  g=history.loc[history.ticker.eq(paper)].sort_values('date');date=g.date.to_numpy();rv=g.rv.to_numpy();pos=np.searchsorted(date,query.iloc[ix].date.to_numpy(),side='left')
  for stop in np.unique(pos[pos>=252]):
   rows=np.asarray(ix)[pos==stop];window=g.iloc[stop-252:stop];assert np.isfinite(window[['rv','jump']]).all().all() and window.rv.gt(0).all() and window.jump.between(0,window.rv).all();V[rows]=levels(rv[stop-252:stop],h);observed[rows]=date[stop-1];warm[rows]=True
 assert (pd.isna(observed)|(observed<query.date.to_numpy())).all()
 return V,observed,warm

def mixed(p,V,j,warm):
 U=(p.w*p.f_harj+(1-p.w)*p.L).to_numpy();C=p.C.to_numpy();M=p.M.to_numpy();D=p.D.to_numpy();F=C*(M*(.75*U+.25*V[:,j])+D);F[~warm]=p[BASE].to_numpy()[~warm]
 beta=np.zeros_like(V);beta[:,j]=.25*C*M;B=np.log(F/p[BASE].to_numpy());return F,beta,B

@lru_cache(None)
def raw(period):
 require_gate();end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period];p=pd.read_parquet(states.prev.PRICE,columns=['ticker','date','rv','jump'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(end))]);assert p.ticker.nunique()==17;p=p.sort_values(['ticker','date']).reset_index(drop=True);e=eligible(p)
 MANIFEST.append(dict(period=period,first=str(p.date.min()),last=str(p.date.max()),rows=len(p),valid=len(e),path=str(states.prev.PRICE),sha256=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()));return p

@lru_cache(None)
def forecasts(period,h,n=509):
 assert n==509;require_gate();base=source.stream(period,h);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();V,observed,warm=activity(base,raw(period),h,U);out={}
 for j,rule in enumerate(RULES):
  p=base.copy();name=f'H509_{rule}';F,beta,B=mixed(p,V,j,warm);p[name]=F;p[['x1','x2','x3']]=V;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=observed;saved=pd.read_parquet(DATA/f'krug_509/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'source_date' in saved:pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  NUMERICAL.append(dict(period=period,h=h,rule=rule,n=len(p),warm=int(warm.sum()),max_dx=float(abs(V-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(F-saved[name]).max())));out[rule]=p
 return out

def channels():
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,509)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/'deep_509/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS509 absolute V and fixed cash-level coefficients',flush=True)

def audit():
 require_gate();metrics.audit(509,predict=forecasts,rules=RULES,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[509]=RULES;core.binding.retained_baseline(509);metrics.old.rmse_comparison(509)
 for rule in RULES:metrics.old.benchmark_tables(509,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUTS509_AUDIT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/AMPLITUDE509_NUMERICS.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-admitted',action='store_true');args=p.parse_args();assert args.run_admitted,'Wait for separate parent signal';APPROVED=True;audit()
