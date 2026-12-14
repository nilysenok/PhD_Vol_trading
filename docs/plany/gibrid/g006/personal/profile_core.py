"""P000 pure formulas; no file reads or real-source execution on import."""
import math
from decimal import Decimal,localcontext
from fractions import Fraction
import numpy as np
import pandas as pd
TICKERS=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
BLOCKS=(('A','2014-01-01','2015-12-31'),('B','2016-01-01','2016-12-31'),('C','2014-01-01','2017-12-31'),('D','2018-01-01','2018-12-31'))
SCALARS=('rv','logrv','jump_positive','jump_half','jump_positive_size','jump_share','rsvneg_share')
BAR_FIELDS=('turnover_hhi','open_turnover_share','close_turnover_share','open_energy_share','close_energy_share','window_body','window_negative')

def rv_values(raw,start,end):
 p=raw.loc[raw.date.between(start,end)].sort_values('date').copy();assert not p.date.duplicated().any()
 rv=p.rv.to_numpy(float);j=p['jump'].to_numpy(float);s=p.rsv_neg.to_numpy(float)
 valid=np.isfinite(rv)&(rv>=0);positive=valid&(rv>0)
 assert np.isfinite(j[valid]).all() and (j[valid]>=0).all() and (j[valid]<=rv[valid]).all(),'Invalid jump source'
 out=p[['ticker','date']].copy();out['rv']=np.where(valid,rv,np.nan);log=np.full(len(p),np.nan);log[positive]=np.log(rv[positive]);out['logrv']=log
 out['jump_positive']=np.where(valid,(j>0).astype(float),np.nan);out['jump_half']=np.where(positive,(j>=rv/2).astype(float),np.nan)
 out['jump_positive_size']=np.where(valid&(j>0),j,np.nan);share=np.full(len(p),np.nan);share[positive]=j[positive]/rv[positive];out['jump_share']=share
 ns=np.full(len(p),np.nan);ok=positive&np.isfinite(s)&(s>=0);ns[ok]=s[ok]/rv[ok];assert ((ns[np.isfinite(ns)]>=0)&(ns[np.isfinite(ns)]<=1+1e-12)).all(),'Invalid semivariance source';out['rsvneg_share']=ns
 for k in (1,5,22,63):out[f'lag{k}_x']=out.logrv.shift(k);out[f'lag{k}_y']=out.logrv
 return out.reset_index(drop=True)

def market_values(raw,start,end):
 p=raw.loc[raw.date.between(start,end)];assert not p.duplicated(['ticker','date']).any()
 a=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=TICKERS).sort_index();valid=np.isfinite(a).all(axis=1)&a.gt(0).all(axis=1);a=np.log(a.loc[valid]);blocks=[]
 for ticker in TICKERS:
  x=np.median(a.drop(columns=ticker).to_numpy(),axis=1);blocks.append(pd.DataFrame(dict(ticker=ticker,date=a.index,market_x=x,market_y=a[ticker].to_numpy())))
 return pd.concat(blocks,ignore_index=True)

def stable_body(open_,close):
 r=np.log(np.asarray(close,float)/np.asarray(open_,float));body=math.fsum(r.tolist())
 if abs(body)<=64*np.finfo(float).eps*max(1.,math.fsum(abs(r).tolist())):
  ratio=Fraction(1)
  for c,o in zip(close,open_):ratio*=Fraction.from_float(float(c))/Fraction.from_float(float(o))
  if ratio==1:return 0.
  with localcontext() as ctx:
   ctx.prec=80;body=float((Decimal(ratio.numerator)/Decimal(ratio.denominator)).ln())
 return body

def bar_values(raw,ticker):
 p=raw.sort_values('timestamp').copy();assert not p.timestamp.duplicated().any()
 minute=(p.timestamp-p.timestamp.dt.normalize()).dt.total_seconds()/60;p=p.loc[minute.between(600,1100)].copy()
 minute=(p.timestamp-p.timestamp.dt.normalize()).dt.total_seconds()/60;assert np.isin(minute,np.arange(600,1101,10)).all()
 prices=p[['open','high','low','close']].to_numpy(float);assert np.isfinite(prices).all() and (prices>0).all()
 assert p.low.le(p.open).all() and p.low.le(p.close).all() and p.high.ge(p.open).all() and p.high.ge(p.close).all()
 assert np.isfinite(p.volume).all() and p.volume.ge(0).all();p['date']=p.timestamp.dt.normalize();out=[]
 for date,q in p.groupby('date',sort=True):
  minutes=((q.timestamp-q.timestamp.dt.normalize()).dt.total_seconds()/60).to_numpy(int);n=len(q);r=np.log(q.close.to_numpy()/q.open.to_numpy());u=(q.close*q.volume).to_numpy(float);assert np.isfinite(u).all();T=float(np.sum(u));E=float(np.sum(r*r));opening=np.isin(minutes,np.arange(600,651,10));closing=np.isin(minutes,np.arange(1050,1101,10))
  row=dict(ticker=ticker,date=date,bars=n,valid24=int(n>=24),open6=int(opening.sum()==6),close6=int(closing.sum()==6),turnover_valid=int(n>=24 and T>0),energy_valid=int(n>=24 and E>0));row.update(dict.fromkeys(BAR_FIELDS,np.nan))
  if n>=24:
   body=stable_body(q.open.to_numpy(),q.close.to_numpy());row['window_body']=body;row['window_negative']=float(body<0)
   if T>0:
    v=u/T;row['turnover_hhi']=float(np.sum(v*v))
    if row['open6']:row['open_turnover_share']=float(np.sum(v[opening]))
    if row['close6']:row['close_turnover_share']=float(np.sum(v[closing]))
   if E>0:
    if row['open6']:row['open_energy_share']=float(np.sum(r[opening]**2)/E)
    if row['close6']:row['close_energy_share']=float(np.sum(r[closing]**2)/E)
  out.append(row)
 return pd.DataFrame(out,columns=['ticker','date','bars','valid24','open6','close6','turnover_valid','energy_valid']+list(BAR_FIELDS))

def task_support(raw,block,start,end):
 out=[];snapshot=pd.Timestamp(end)+pd.Timedelta(days=1)
 for ticker in TICKERS:
  p=raw.loc[raw.ticker.eq(ticker)&raw.date.between(start,end)].sort_values('date');rv=p.rv.to_numpy(float)
  for h in (1,5,22):
   count=max(0,len(p)-h);target=rv[h:];tp=p.date.to_numpy()[h:];mature=tp<snapshot.to_datetime64()
   out.append(dict(block=block,ticker=ticker,h=h,n_axis=len(p),n_origins_with_target=count,n_mature=int(mature.sum()),n_target_positive=int((mature&np.isfinite(target)&(target>0)).sum()),n_target_zero=int((mature&np.isfinite(target)&(target==0)).sum()),n_target_nonfinite=int((mature&~np.isfinite(target)).sum())))
 return out

def primitive_arrays(frame,spec):
 name=spec['primitive']
 if spec['statistic'] in ('correlation','intercept','slope','half_life'):return frame[name+'_x'].to_numpy(float),frame[name+'_y'].to_numpy(float)
 return frame[name].to_numpy(float),None

def calculate(x,y,kind,minimum):
 if y is not None:
  valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid];n=len(x)
  if n<minimum:return np.nan,n,'min_history'
  if np.max(x)==np.min(x):return np.nan,n,'zero_variance'
  dx=x-x.mean();dy=y-y.mean();xx=float(np.sum(dx*dx));xy=float(np.sum(dx*dy));yy=float(np.sum(dy*dy))
  if xx<=0:return np.nan,n,'zero_variance'
  beta=xy/xx
  if kind=='slope':return beta,n,''
  if kind=='intercept':return float(y.mean()-beta*x.mean()),n,''
  if kind=='half_life':
   if beta<=0:return np.nan,n,'oscillatory'
   if beta>=1:return np.nan,n,'nondecaying'
   return float(np.log(.5)/np.log(beta)),n,''
  if yy<=0 or np.max(y)==np.min(y):return np.nan,n,'zero_variance'
  return xy/math.sqrt(xx*yy),n,''
 x=x[np.isfinite(x)];n=len(x)
 if n<minimum:return np.nan,n,'min_history'
 if kind=='mean':value=float(np.mean(x))
 elif kind=='median':value=float(np.median(x))
 elif kind=='iqr':value=float(np.quantile(x,.75,method='linear')-np.quantile(x,.25,method='linear'))
 elif kind=='mad':value=float(np.median(abs(x-np.median(x))))
 else:raise ValueError(kind)
 return value,n,''

def statistic(frame,spec):
 x,y=primitive_arrays(frame,spec);return calculate(x,y,spec['statistic'],int(spec['min_n']))

def block_indices(n,rng,B=499,L=22):
 if n<L:return np.empty((0,n),dtype=int)
 starts=rng.integers(0,n-L+1,size=(B,int(np.ceil(n/L))))
 return (starts[:,:,None]+np.arange(L)[None,None,:]).reshape(B,-1)[:,:n]

def summarize(frame,specs,indices,block,ticker,support):
 out=[]
 for spec in specs:
  x,y=primitive_arrays(frame,spec);kind=spec['statistic'];minimum=int(spec['min_n']);value,n,reason=calculate(x,y,kind,minimum);boot=[]
  for ix in indices:
   z,_,_=calculate(x[ix],None if y is None else y[ix],kind,minimum)
   if np.isfinite(z):boot.append(z)
  lo=hi=np.nan;ci_reason=''
  if not np.isfinite(value):ci_reason='point_undefined'
  elif len(boot)<250:ci_reason='insufficient_bootstrap'
  else:lo,hi=np.quantile(boot,[.025,.975],method='linear')
  out.append(dict(block=block,ticker=ticker,h=0,field=spec['field'],estimate=value,n=n,reason=reason,ci_low=lo,ci_high=hi,bootstrap_defined=len(boot),ci_reason=ci_reason,unit=spec['unit'],support=support))
 return out
