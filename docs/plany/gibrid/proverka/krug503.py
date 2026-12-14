"""Independent K506 spillover and six-member JOINT; no executor imports."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
source=load('krugi411_413');states=load('krugi66_71');deep=load('deep_round_audit')
metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES=('P5','P22','P63');metrics.old.RULES[503]=RULES
TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
FIELDS=['rv','jump','rsv_neg','rv_evening'];APPROVED=False;MANIFEST=[];NUMERICAL=[]
def require_gate():assert APPROVED and (ROOT/'krug_503/REZ.csv').is_file(),'Wait for parent real-data signal'

def common_states(raw,universe=TICKERS):
 assert not raw.duplicated(['ticker','date']).any();dates=np.sort(raw.date.unique());grids={c:raw.pivot(index='date',columns='ticker',values=c).reindex(index=dates,columns=list(universe)).to_numpy() for c in FIELDS}
 valid=np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in grids.values()])&(grids['rv']>0).all(axis=1)
 rv=grids['rv'][valid];result={name:(grids[col][valid]>=rv/2) for name,col in [('j','jump'),('e','rv_evening'),('b','rsv_neg')]}
 return dates[valid],result

def activity(query,raw,universe=TICKERS):
 dates,flags=common_states(raw,universe);out=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');pos=np.searchsorted(dates,query.date.to_numpy(),side='left')-1
 good=pos>=1;rows=np.flatnonzero(good)
 if len(rows):
  at=pos[rows];paper=pd.Index(universe).get_indexer(query.iloc[rows].ticker);assert (paper>=0).all();observed[rows]=dates[at]
  j,e,b=flags['j'][at],flags['e'][at],flags['b'][at];priorj,priorb=flags['j'][at-1],flags['b'][at-1];idx=np.arange(len(rows));new=j&~priorj;persistent=b&priorb
  out[rows,0]=~j[idx,paper]&((new.sum(axis=1)-new[idx,paper])>=1)
  out[rows,1]=~e[idx,paper]&((e.sum(axis=1)-e[idx,paper])>(len(universe)-1)/2)
  out[rows,2]=~b[idx,paper]&((persistent.sum(axis=1)-persistent[idx,paper])>(len(universe)-1)/2)
 assert (pd.isna(observed)|(observed<query.date.to_numpy())).all()
 return out,observed

def excess(p,x,j):
 active=x[:,j].astype(bool);r=p.rv.to_numpy()/p[BASE].to_numpy()-1;rows=np.flatnonzero(active);rows=rows[np.argsort(p.tp.to_numpy()[rows],kind='stable')]
 globaltp=p.tp.to_numpy()[rows];sums=np.r_[0.,np.cumsum(r[rows])];count=np.searchsorted(globaltp,p.date.to_numpy(),side='left');g=sums[count]/(count+17);u=np.zeros(len(p))
 for paper,ix in p.groupby('ticker',sort=False).indices.items():
  history=rows[p.ticker.to_numpy()[rows]==paper];where=np.searchsorted(p.tp.to_numpy()[history],p.date.to_numpy()[ix],side='left');local=np.r_[0.,np.cumsum(r[history])][where];u[ix]=(local+17*g[ix])/(where+17)
 return np.maximum(u,0.)

@lru_cache(None)
def raw(period):
 require_gate();end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
 p=pd.read_parquet(states.prev.PRICE,columns=['ticker','date']+FIELDS,filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(end))]);assert set(p.ticker)==set(TICKERS);p=p.sort_values(['ticker','date']).reset_index(drop=True)
 MANIFEST.append(dict(period=period,first=str(p.date.min()),last=str(p.date.max()),rows=len(p),path=str(states.prev.PRICE),sha256=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()));return p

@lru_cache(None)
def forecasts(period,h,n=503):
 assert n==503;require_gate();base=source.stream(period,h);x,observed=activity(base,raw(period));out={}
 for j,rule in enumerate(RULES):
  p=base.copy();u=excess(p,x,j);beta=np.zeros_like(x);beta[:,j]=u;name=f'H503_{rule}';p[name]=p[BASE].to_numpy()*(1+x[:,j]*u);B=np.log(p[name].to_numpy()/p[BASE].to_numpy());p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=observed
  saved=pd.read_parquet(DATA/f'krug_503/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'source_date' in saved:pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  NUMERICAL.append(dict(period=period,h=h,rule=rule,n=len(p),active=int(x[:,j].sum()),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max())));out[rule]=p
 return out

def channels():
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,503)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/'deep_503/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS503',flush=True)

def joint(p,loss0,changes):
 changes=np.asarray(changes,float);assert changes.ndim==2 and changes.shape[0]==len(p);wins=changes<0;union=wins.any(axis=1);gain=np.maximum(-changes,0.);daily=pd.DataFrame(changes).groupby(p.date.reset_index(drop=True)).sum().to_numpy();center=daily-daily.mean(axis=0);cross=center.T@center;variance=np.diag(cross);den=np.sqrt(variance[:,None]*variance[None,:]);corr=np.divide(cross,den,out=np.full_like(cross,np.nan),where=den>0)
 result=dict(any_win=int(union.sum()),all_win=int(wins.all(axis=1).sum()),ceiling=float(np.sum(loss0[union])),oracle=float(np.sum(gain.max(axis=1))))
 for i in range(changes.shape[1]):
  for j in range(i+1,changes.shape[1]):result[f'c{i+1}{j+1}']=corr[i,j]
 assert result['all_win']<=result['any_win']<=len(p) and result['oracle']<=result['ceiling']+2e-13
 return result,variance

def joint_audit():
 require_gate();rows=[];variances=[]
 for period in ('full','T2019'):
  for h in (1,5,22):
   p=deep.baseline(period,h);change=[];loss0=None
   for n in (502,503):
    for rule in RULES:
     name=f'H{n}_{rule}';saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet',columns=deep.KEY+[name]);pd.testing.assert_frame_equal(p,saved[deep.KEY],check_exact=True);values,axes,loss0,*_=deep.contributions(p,saved[name].to_numpy());change.append(values[:,1])
   change=np.column_stack(change)
   for label,idx in [(502,slice(0,3)),(503,slice(3,6)),(0,slice(0,6))]:
    result,v=joint(p,loss0,change[:,idx]);rows.append(dict(k=label,period=period,h=h,**result));variances.extend(dict(k=label,period=period,h=h,member=j+1,variance=float(value)) for j,value in enumerate(v))
 cells,maximum=deep.compare(rows,pd.read_csv(ROOT/'deep_503/JOINT.csv'),['k','period','h']);pd.DataFrame(variances).to_csv(ROOT/'proverka/JOINT_503_VARIANCES.csv',index=False);print('PASS JOINT503',len(rows),'rows',cells,'cells max',maximum,'all widths3/3/6 and15 pair correlations',flush=True)

def audit():
 require_gate();metrics.audit(503,predict=forecasts,rules=RULES,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[503]=RULES;core.binding.retained_baseline(503);metrics.old.rmse_comparison(503)
 for rule in RULES:metrics.old.benchmark_tables(503,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUTS503_AUDIT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/SPILLOVER503_NUMERICS.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-admitted',action='store_true');p.add_argument('--joint',action='store_true');args=p.parse_args();assert args.run_admitted,'Wait for separate parent signal';APPROVED=True
 joint_audit() if args.joint else audit()
