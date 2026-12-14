"""Independent K483–485 telescopic discrepancy and QLIKE response geometry."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
source=load('krugi411_413');metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES={n:('P5','P22','P63') for n in (480,481,482)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def design(p):
 K=p.f_harj.to_numpy();U=p.w.to_numpy()*K+(1-p.w.to_numpy())*p.L.to_numpy();F=p[BASE].to_numpy();M=p.M.to_numpy();raw=np.column_stack([(U-K)/F,(M-1)*U/F,(F-M*U)/F])
 np.testing.assert_allclose(raw.sum(axis=1),1-K/F,rtol=1e-12,atol=1e-14)
 x=raw/(1+abs(raw));q=p.C.to_numpy()*M*U/F;assert np.isfinite(x).all() and np.isfinite(q).all() and (q>0).all()
 return x,q,raw

def contributions(p,x,q,n):
 assert n in (481,482);ratio=p.rv.to_numpy()/p[BASE].to_numpy();scaled=x*q[:,None]
 rhs=scaled*(ratio-1)[:,None];covariance=np.einsum('ni,nj->nij',scaled,scaled)
 if n==482:covariance=covariance*ratio[:,None,None]
 return covariance,rhs

def regression(p,x,q,n,k):
 if n==480:
  fit=p.copy();fit['F']=p[BASE];return source.slopes.regression(fit,x,k)
 covariance,rhs=contributions(p,x,q,n)
 columns={f'q{j}':covariance.reshape(len(x),9)[:,j] for j in range(9)};columns.update({f'g{j}':rhs[:,j] for j in range(3)})
 totals=pd.DataFrame(columns).assign(tp=p.tp.to_numpy()).groupby('tp').sum().cumsum();pos=totals.index.searchsorted(p.date,side='left')
 H=np.concatenate([np.zeros((1,3,3)),totals[[f'q{j}' for j in range(9)]].to_numpy().reshape(-1,3,3)]);g=np.vstack([np.zeros((1,3)),totals[[f'g{j}' for j in range(3)]].to_numpy()])
 common=np.linalg.solve(H[pos]+17*np.eye(3),g[pos,:,None])[...,0];betas=np.zeros_like(x)
 for ticker,ix in p.groupby('ticker',sort=False).indices.items():
  ordered=np.asarray(ix)[np.argsort(p.tp.to_numpy()[ix],kind='stable')];localH=np.concatenate([np.zeros((1,3,3)),np.cumsum(covariance[ordered],axis=0)]);localg=np.vstack([np.zeros((1,3)),np.cumsum(rhs[ordered],axis=0)])
  where=np.searchsorted(p.tp.to_numpy()[ordered],p.date.to_numpy()[ix],side='left');betas[ix]=np.linalg.solve(localH[where]+k*np.eye(3),(localg[where]+k*common[ix])[...,None])[...,0]
 B=np.clip(np.einsum('ij,ij->i',x,betas),-np.log(2),np.log(2));return B,betas

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=source.stream(period,h);x,q,raw=design(base);out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=regression(base,x,q,n,int(rule[1:]));p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'q' in saved:np.testing.assert_allclose(q,saved.q,rtol=1e-12,atol=1e-14,err_msg='q')
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,rows=len(p),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(p[name]-saved[name]).max())))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS',n,'compressed original x, not q*x',flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(source.MANIFEST).to_csv(ROOT/f'proverka/INPUTS{n}_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/GEOMETRY_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
