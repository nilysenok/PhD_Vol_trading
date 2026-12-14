"""Independent K509 last two individual completed windows, no author imports."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
source=load('krugi411_413');bars=load('krugi111_113')
metrics,core,ROOT,DATA,BASE=source.metrics,source.core,source.ROOT,source.DATA,source.BASE
RULES=('P5','P22','P63');metrics.old.RULES[506]=RULES
APPROVED=False;MANIFEST=[];NUMERICAL=[]
def require_gate():assert APPROVED and (ROOT/'krug_506/REZ.csv').is_file(),'Wait for individual parent signal'

def balanced(u,v):
 u=np.asarray(u,float);v=np.asarray(v,float);den=abs(u)+abs(v);return np.divide(2*np.minimum(abs(u),abs(v)),den,out=np.zeros_like(den),where=den>0)

def daily(frame):
 assert not frame.duplicated(['ticker','timestamp']).any();rows=[]
 p=frame.copy();p['date']=p.timestamp.dt.normalize();elapsed=p.timestamp-p['date'];p=p.loc[elapsed.between(pd.Timedelta(hours=10),pd.Timedelta(hours=18,minutes=20))]
 for paper,history in p.groupby('ticker',sort=False):
  previous=None
  for date,g in history.groupby('date',sort=True):
   g=g.sort_values('timestamp')
   if len(g)<24:continue
   prices=g[['open','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
   x=np.zeros(3)
   if previous is not None:
    oldopen,oldclose=previous;L=np.log(oldclose[-1]/oldopen[-6]);G=np.log(prices[0,0]/oldclose[-1]);A=np.log(prices[5,1]/prices[0,0]);Z=np.log(prices[-1,1]/prices[5,1])
    if abs(G)<np.log(2.):x=np.array([balanced(G,A) if G*A<0 else 0.,balanced(L,G) if L*G>0 else 0.,balanced(G,Z) if G*Z>0 and abs(A)<abs(G) else 0.])
   rows.append(dict(ticker=paper,date=date,x1=x[0],x2=x[1],x3=x[2],pair=previous is not None));previous=prices[:,0],prices[:,1]
 return pd.DataFrame(rows,columns=['ticker','date','x1','x2','x3','pair'])

def activity(query,history):
 x=np.zeros((len(query),3));observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for paper,ix in query.groupby('ticker',sort=False).indices.items():
  g=history.loc[history.ticker.eq(paper)].sort_values('date');pos=np.searchsorted(g.date.to_numpy(),query.iloc[ix].date.to_numpy(),side='left')-1;valid=pos>=0;rows=ix[valid];at=pos[valid]
  if len(rows):x[rows]=g[['x1','x2','x3']].to_numpy()[at];observed[rows]=g.date.to_numpy()[at]
 assert (pd.isna(observed)|(observed<query.date.to_numpy())).all()
 return x,observed

def coefficients(p,x,j):
 r=p.rv.to_numpy()/p[BASE].to_numpy()-1;xx=x[:,j];tp=p.tp.to_numpy();ordered=np.argsort(tp,kind='stable');rhs=xx*r;gram=xx*xx;pos=np.searchsorted(tp[ordered],p.date.to_numpy(),side='left');g=np.r_[0.,np.cumsum(rhs[ordered])][pos]/(17+np.r_[0.,np.cumsum(gram[ordered])][pos]);u=np.zeros(len(p))
 for paper,ix in p.groupby('ticker',sort=False).indices.items():
  rows=np.asarray(ix)[np.argsort(tp[ix],kind='stable')];where=np.searchsorted(tp[rows],p.date.to_numpy()[ix],side='left');u[ix]=(np.r_[0.,np.cumsum(rhs[rows])][where]+17*g[ix])/(17+np.r_[0.,np.cumsum(gram[rows])][where])
 return np.clip(u,-.5,0.) if j==0 else np.maximum(u,0.)

@lru_cache(None)
def raw(period):
 require_gate();prior=pd.read_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv').set_index(['period','ticker']);blocks=[];end=pd.Timestamp(bars.ENDS[period])+pd.Timedelta(days=1)
 for paper in bars.TICKERS:
  path=bars.DIR/f'{paper}.parquet';p=pd.read_parquet(path,columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)]);clean=bars.clean(p,paper);sha=hashlib.sha256(pd.util.hash_pandas_object(clean,index=False).to_numpy().tobytes()).hexdigest();ref=prior.loc[(period,paper)];assert sha==ref.sha256_normalized and len(p)==ref.raw_rows and len(clean)==ref.selected_rows
  selected=p.loc[p.timestamp.isin(clean.timestamp),['timestamp','open','close']].copy();selected['ticker']=paper;selected=selected.sort_values('timestamp').reset_index(drop=True);MANIFEST.append(dict(period=period,ticker=paper,raw_rows=len(p),selected_rows=len(selected),last=str(selected.timestamp.max()),sha256_111=sha,sha256_prices=hashlib.sha256(pd.util.hash_pandas_object(selected,index=False).to_numpy().tobytes()).hexdigest()));blocks.append(selected)
 print('PASS50617 archived111 source hashes, OHLC validity and cutoff',period,flush=True);return pd.concat(blocks,ignore_index=True)

@lru_cache(None)
def history(period):require_gate();return daily(raw(period))

@lru_cache(None)
def forecasts(period,h,n=506):
 assert n==506;require_gate();base=source.stream(period,h);x,observed=activity(base,history(period));out={}
 for j,rule in enumerate(RULES):
  p=base.copy();b=coefficients(p,x,j);beta=np.zeros_like(x);beta[:,j]=b;name=f'H506_{rule}';p[name]=p[BASE].to_numpy()*(1+x[:,j]*b);B=np.log(p[name].to_numpy()/p[BASE].to_numpy());p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=observed;saved=pd.read_parquet(DATA/f'krug_506/{name}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'source_date' in saved:pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
  NUMERICAL.append(dict(period=period,h=h,rule=rule,n=len(p),active=int((x[:,j]>0).sum()),max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max())));out[rule]=p
 return out

def channels():
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,506)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/'deep_506/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14);print('PASS CHANNELS506',flush=True)

def audit():
 require_gate();metrics.audit(506,predict=forecasts,rules=RULES,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[506]=RULES;core.binding.retained_baseline(506);metrics.old.rmse_comparison(506)
 for rule in RULES:metrics.old.benchmark_tables(506,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/BARS506_INPUT_AUDIT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/BETWEEN506_NUMERICS.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-admitted',action='store_true');args=p.parse_args();assert args.run_admitted,'Wait for separate parent signal';APPROVED=True;audit()
