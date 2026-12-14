"""Independent K381–383 target-date contribution energy and shrinkage."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked375',Path(__file__).with_name('krugi375_377.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (378,379,380)};metrics.old.RULES.update(RULES)
APPROVED=set();NUMERICAL=[];CANONICAL_INPUTS=False
def require_gate(n):
 assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file(),'Wait for published REZ of this individual round'
 old.APPROVED.add(n-3)

def moment_lookup(dates,left,right,query):
 outer=np.einsum('ni,nj->nij',left,right).reshape(len(left),9)
 sums=pd.DataFrame(outer,index=pd.DatetimeIndex(dates)).groupby(level=0).sum().cumsum()
 pos=sums.index.searchsorted(query,side='left')
 return np.vstack([np.zeros((1,9)),sums.to_numpy()])[pos].reshape(-1,3,3)

def reliable(history,X,query,Q,k):
 table=core.cumulative(history,X);H,g=core.lookup(table,query.date)
 common=np.linalg.solve(H+17*np.eye(3)[None,:,:],g[:,:,None])[:,:,0]
 U=table.groupby('tp')[[f'g{i}' for i in range(3)]].sum()
 GG=moment_lookup(U.index,U.to_numpy(),U.to_numpy(),query.date)
 beta=np.zeros((len(query),3));vg=np.zeros(len(query));vl=vg.copy();vc=vg.copy();identity=vg.copy()
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  local=table.loc[history.ticker.to_numpy()==ticker];h,ys=core.lookup(local,query.iloc[ix].date)
  L=h+k*np.eye(3)[None,:,:]
  beta[ix]=np.linalg.solve(L,(ys+k*common[ix])[:,:,None])[:,:,0]
  r=np.linalg.solve(L,Q[ix,:,None])[:,:,0]
  a=k*np.linalg.solve(H[ix]+17*np.eye(3)[None,:,:],r[:,:,None])[:,:,0]
  V=local.groupby('tp')[[f'g{i}' for i in range(3)]].sum();shared=U.reindex(V.index).to_numpy()
  LL=moment_lookup(V.index,V.to_numpy(),V.to_numpy(),query.iloc[ix].date)
  GL=moment_lookup(V.index,shared,V.to_numpy(),query.iloc[ix].date)
  vg[ix]=np.einsum('ni,nij,nj->n',a,GG[ix],a)
  vl[ix]=np.einsum('ni,nij,nj->n',r,LL,r)
  vc[ix]=2*np.einsum('ni,nij,nj->n',a,GL,r)
  identity[ix]=np.sum(a*g[ix],axis=1)+np.sum(r*ys,axis=1)
 z=np.sum(Q*beta,axis=1);W=vg+vl+vc
 np.testing.assert_allclose(z,identity,rtol=1e-12,atol=1e-14)
 assert np.isfinite(W).all() and (W>=0).all(),'Negative energy requires direct target-date audit'
 denominator=z*z+W;u=np.divide(z*z,denominator,out=np.zeros(len(z)),where=denominator!=0)
 adjusted=beta*u[:,None];B=np.clip(np.sum(Q*adjusted,axis=1),-np.log(2),np.log(2))
 return dict(beta=adjusted,B=B,z=z,u=u,vg=vg,vl=vl,vc=vc,W=W)

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.frozen(period,h);x,date=old.features(base,old.history(period,n-3),h);raw_dx=0.
 if CANONICAL_INPUTS:
  source=pd.read_parquet(DATA/f'krug_{n-3}/H{n-3}_P22_{period}_h{h}.parquet')
  pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
  pd.testing.assert_series_equal(pd.Series(date),source.source_date.reset_index(drop=True),check_names=False,check_exact=True)
  frozen=source[['x1','x2','x3']].to_numpy();np.testing.assert_allclose(x,frozen,rtol=1e-12,atol=1e-14);raw_dx=float(abs(x-frozen).max());x=frozen
 out={}
 for rule in RULES[n]:
  value=reliable(base,x,base,x,int(rule[1:]));p=base.copy()
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=value['beta'];p['source_date']=date
  for col in ('B','z','u','vg','vl','vc','W'):p[col]=value[col]
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  for col in ('x1','x2','x3','b1','b2','b3','B','z','u','vg','vl','vc',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_du=float(abs(p.u-saved.u).max()),max_dz=float(abs(p.z-saved.z).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),minimum_W=float(p.W.min()),rows=len(p),raw_reconstructed_dx=raw_dx,canonical_inputs=CANONICAL_INPUTS))
  out[rule]=p
 return out

def channels(n):
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
 np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print(n,'CHANNELS: adjusted slopes, all3h PASS',flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B','z','u','vg','vl','vc'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(old.MANIFEST).to_csv(ROOT/f'proverka/BAR{n}_INPUT_AUDIT.csv',index=False)
 pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/RELIABILITY_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);p.add_argument('--canonical-inputs',action='store_true');args=p.parse_args();APPROVED.update(args.n);CANONICAL_INPUTS=args.canonical_inputs
 for n in args.n:audit(n)
