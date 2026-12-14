"""Independent K447–449 lag/reverse/current market-transfer controls."""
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
RULES={n:('P5','P22','P63') for n in (444,445,446)};metrics.old.RULES.update(RULES)
APPROVED=set();MANIFEST=[];NUMERICAL=[]

def require_gate(n):assert n in APPROVED and (ROOT/f'krug_{n}/REZ.csv').is_file() and (ROOT/f'deep_{n}/CHANNELS.csv').is_file(),'Wait for individual REZ and CHANNELS'


external=load('krugi117_119');rvi=load('krugi108_110')


def transfer(history_y,history_x,control_y,control_x,current_y,current_x,current_control_y,current_control_x):
 y=np.asarray(history_y,float);X=np.asarray(history_x,float);ay=np.asarray(control_y,float);ax=np.asarray(control_x,float)
 assert len(y)==63 and X.shape==(63,3)
 dy=np.sum(ay*ay);dx=np.sum(ax*ax)
 if dy==0 or dx==0:return np.zeros(3)
 by=np.sum(ay*y)/dy;bx=np.sum(ax[:,None]*X,axis=0)/dx
 ey=y-by*ay;ex=X-ax[:,None]*bx
 new_y=current_y-by*current_control_y;new_x=np.asarray(current_x)-bx*current_control_x
 sy=np.sqrt(np.mean(ey*ey));sx=np.sqrt(np.mean(ex*ex,axis=0));den=np.sum(ex*ex,axis=0)
 beta=np.divide(np.sum(ex*ey[:,None],axis=0),den,out=np.zeros(3),where=den>0)
 if sy==0:return np.zeros(3)
 out=(np.abs(new_y-beta*new_x)-np.abs(new_y))/sy;out[sx==0]=0.
 return np.clip(out,-3,3)


def pairs(index):
 dates=pd.DatetimeIndex(index);gap=np.diff(dates.to_numpy())/np.timedelta64(1,'D');right=np.flatnonzero((gap>0)&(gap<=7))+1
 return right-1,right


def daily(frame,n):
 assert frame.index.is_monotonic_increasing and not frame.index.duplicated().any()
 l,d=pairs(frame.index);v=np.ascontiguousarray(frame[['Y','U','C','B','A']].to_numpy());s,q=(d,l) if n==444 else (l,d) if n==445 else (d,d)
 assert n in (444,445,446);y=v[s,0];X=v[q,1:4];ay=v[s,4];ax=v[q,4];rows=[]
 for j in range(63,len(d)):
  x=transfer(y[j-63:j],X[j-63:j],ay[j-63:j],ax[j-63:j],y[j],X[j],ay[j],ax[j]);rows.append((frame.index[d[j]],*x))
 return pd.DataFrame(rows,columns=['date','x1','x2','x3'])


@lru_cache(None)
def panels(period):
 stocks=old.raw(period);m=external.histories(period);rv=rvi.observed(period)
 factors=pd.concat([np.log(rv.r/rv.e).rename('U'),m['CNYRUB_TOM'].rename('C'),(-m['RGBI']).rename('B'),(-m['IMOEX']).rename('A')],axis=1).dropna()
 out={}
 for ticker,p in stocks.groupby('ticker',sort=False):
  p=p.copy();p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60;assert np.isin(p.minute,np.arange(600,1101,10)).all()
  grid=p.pivot(index='date',columns='minute',values='r').reindex(columns=np.arange(600,1101,10)).dropna();Y=grid.sum(axis=1).rename('Y');frame=pd.concat([Y,factors],axis=1,join='inner').dropna().sort_index();assert np.isfinite(frame).all(axis=None)
  out[ticker]=frame;MANIFEST.append(dict(period=period,ticker=ticker,common_dates=len(frame),eligible_pairs=len(pairs(frame.index)[0]),first=str(frame.index.min()),last=str(frame.index.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes()).hexdigest()))
 return out


@lru_cache(None)
def history(period,n):
 require_gate(n);blocks=[]
 for ticker,frame in panels(period).items():
  block=daily(frame,n);block['ticker']=ticker;blocks.append(block)
 return pd.concat(blocks,ignore_index=True)


@lru_cache(None)
def forecasts(period,h,n):
 require_gate(n);base=old.old.frozen(period,h);x,date=old.features(base,history(period,n),h);fit=base.copy();fit['F']=base[BASE];out={}
 for rule in RULES[n]:
  p=base.copy();B,beta=slopes.regression(fit,x,int(rule[1:]))
  p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
  name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
  saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
  if n in (445,446):
   reference=pd.read_parquet(DATA/f'krug_444/H444_{rule}_{period}_h{h}.parquet');pd.testing.assert_series_equal(saved.source_date,reference.source_date,check_names=False,check_exact=True)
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
 if n==444:return
 control=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');reference=pd.read_csv(ROOT/'krug_444/REZ.csv');saved=pd.read_csv(ROOT/f'krug_{n}/CONTRAST.csv')
 assert len(saved)==36 and not saved.duplicated(['period','h','k']).any()
 for row in saved.itertuples(index=False):
  a=reference.loc[reference.period.eq(row.period)&reference.h.eq(row.h)&reference.pravilo.eq(f'H444_P{row.k}')];b=control.loc[control.period.eq(row.period)&control.h.eq(row.h)&control.pravilo.eq(f'H{n}_P{row.k}')]
  assert len(a)==len(b)==1;np.testing.assert_allclose(row.delta,a.m17.iloc[0]-b.m17.iloc[0],rtol=1e-12,atol=1e-14)
 print('PASS CONTRAST 444 minus control, all36 registered rows',n,flush=True)


def audit(n):
 require_gate(n);metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
 for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
 channels(n);contrast(n);pd.DataFrame(MANIFEST).to_csv(ROOT/f'proverka/TRANSFER{n}_INPUT_AUDIT.csv',index=False);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/TRANSFER_NUMERICS_{n}.csv',index=False)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='+',type=int,choices=RULES);args=p.parse_args();APPROVED.update(args.n)
 for n in args.n:audit(n)
