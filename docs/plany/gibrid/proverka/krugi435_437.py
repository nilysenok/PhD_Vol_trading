"""Independent K438–440: random-other-paper shared exceedance C/P/S."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
source=load('krugi411_413');pooled=load('krugi315_317')
metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES={n:('P5','P22','P63') for n in (435,436,437)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]
def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'

def full_panel(base,universe):
 p=base[['ticker','tp','rv',BASE]].copy();p['z']=p.rv/p[BASE]
 assert np.isfinite(p.z).all() and p.z.gt(0).all()
 duplicates=p.duplicated(['ticker','tp'],keep=False)
 if duplicates.any():assert p.loc[duplicates].groupby(['ticker','tp']).z.nunique().eq(1).all()
 p=p.drop_duplicates(['ticker','tp']);assert set(p.ticker)<=set(universe)
 return p.pivot(index='tp',columns='ticker',values='z').reindex(columns=list(universe)).sort_index().dropna()

def labels(z):
 z=np.asarray(z,float);assert z.ndim==2 and z.shape[1]==17 and np.isfinite(z).all() and (z>0).all()
 r=np.maximum(z-1,0);pair=np.minimum(r[:,:,None],r[:,None,:]);idx=np.arange(17);pair[:,idx,idx]=0.
 D=pair.sum(axis=2)/16;hit=r>0;P=hit*(hit.sum(axis=1)[:,None]-hit)/16;C=z-D
 assert (D>=0).all();assert (D<=r+1e-12*np.maximum(1,r)).all();np.testing.assert_array_equal(D[P==0],0.)
 return C,P,D


def groups(query,panel):
 pos=panel.index.searchsorted(query.date,side='left');g=np.full(len(query),4,dtype=int)
 observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');valid=pos>0
 if valid.any():
  chosen=panel.to_numpy()[pos[valid]-1];hit=chosen>1
  own=np.array([panel.columns.get_loc(t) for t in query.loc[valid,'ticker']]);own_hit=hit[np.arange(len(chosen)),own]
  others=hit.sum(axis=1)-own_hit.astype(int);g[valid]=2*(others>=8)+own_hit.astype(int)
  observed[valid]=panel.index.to_numpy()[pos[valid]-1]
 assert (observed[valid]<query.date.to_numpy()[valid]).all()
 return g,observed


def training(base,panel):
 full=base.tp.isin(panel.index);fit=base.loc[full].copy().reset_index(drop=True);fit['group'],_=groups(fit,panel)
 C,P,D=labels(panel.to_numpy());dates=panel.index.get_indexer(fit.tp);tickers=panel.columns.get_indexer(fit.ticker)
 fit['normal_target']=C[dates,tickers];fit['prob_target']=P[dates,tickers];fit['size_target']=D[dates,tickers]
 return fit


def estimate(fit,numerator,denominator,hg,query,qg,k,prior):
 table=pd.DataFrame(dict(ticker=fit.ticker.to_numpy(),tp=fit.tp.to_numpy(),group=hg,sum=numerator,count=denominator))
 values=pooled.lookup(table,query.date);A=(values[:,0]+17*prior)/(values[:,1]+17);U=np.empty(len(query))
 for group in np.unique(qg):
  ix=np.flatnonzero(qg==group);group_history=table.loc[table.group.eq(group)];values=pooled.lookup(group_history,query.iloc[ix].date);G=(values[:,0]+17*A[ix])/(values[:,1]+17)
  for ticker in query.iloc[ix].ticker.unique():
   at=np.flatnonzero(query.iloc[ix].ticker.to_numpy()==ticker);rows=ix[at];values=pooled.lookup(group_history.loc[group_history.ticker.eq(ticker)],query.iloc[rows].date)
   U[rows]=(values[:,0]+k*G[at])/(values[:,1]+k)
 return U


def estimate_all(fit,query,g,k):
 hg=fit.group.to_numpy(int);zero_h=np.zeros(len(fit),int);zero_q=np.zeros(len(query),int);conditional=[];unconditional=[]
 for col,prior in [('normal_target',1.),('prob_target',0.),('size_target',0.)]:
  den=fit.prob_target.to_numpy() if col=='size_target' else np.ones(len(fit));num=fit[col].to_numpy()
  conditional.append(estimate(fit,num,den,hg,query,g,k,prior));unconditional.append(estimate(fit,num,den,zero_h,query,zero_q,k,prior))
 return conditional,unconditional

def log_channels(conditional,unconditional,n):
 C,P,S=conditional;C0,P0,S0=unconditional
 T0=C0+P0*S0;T1=C+P0*S0;T2=C+P*S0 if n>=436 else T1;T3=C+P*S if n>=437 else T2
 T=np.column_stack([T0,T1,T2,T3]);assert np.isfinite(T).all() and (T>0).all()
 x=np.log(T[:,1:]/T[:,:-1]);equal=T[:,3]==T[:,0];x[equal,2]=-(x[equal,0]+x[equal,1])
 np.testing.assert_array_equal(x[equal].sum(axis=1),0.)
 return x,np.clip(x.sum(axis=1),-np.log(2),np.log(2))

@lru_cache(None)
def inputs(period,h):
 base=source.stream(period,h);panel=full_panel(base,source.old.bars.TICKERS);fit=training(base,panel);g,date=groups(base,panel)
 assert len(fit)==17*len(panel) and fit.tp.isin(panel.index).all()
 MANIFEST.append(dict(period=period,h=h,query_rows=len(base),training_rows=len(fit),full_target_dates=len(panel),min_u=str(panel.index.min()),max_u=str(panel.index.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(fit[['ticker','date','tp','rv',BASE,'group','normal_target','prob_target','size_target']],index=False).to_numpy().tobytes()).hexdigest()))
 return base,fit,g,date

@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base,fit,g,date=inputs(period,h);out={}
 for rule in RULES[n]:
  values,unconditional=estimate_all(fit,base,g,int(rule[1:]));x,B=log_channels(values,unconditional,n)
  p=base.copy();p['source_date']=date;p[['gC','gP','gS']]=np.repeat(g[:,None],3,axis=1);p['G']=g
  p[['normal','prob','sizeJ']]=np.column_stack(values);p[['normal0','prob0','sizeJ0']]=np.column_stack(unconditional)
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=1.;p['B']=B
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  np.testing.assert_array_equal(p.G,saved.G)
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),rows=len(p)))
  out[rule]=p
 return out

def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index();rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,stored.index);np.testing.assert_allclose(own.to_numpy(),stored[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'fixed b=1, log_steps360 before clip, all3h',flush=True)

def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'G','x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/PAIR{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/PAIR_NUMERICS_{n}.csv',index=False)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='+',type=int,choices=RULES);args=parser.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
