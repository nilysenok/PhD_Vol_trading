"""Independent K596 guarded early reads and causal personal states, no model imports."""
from pathlib import Path
from math import fsum
import hashlib
import numpy as np,pandas as pd,pyarrow.dataset as ds
import core593 as core
REPO=Path(__file__).resolve().parents[4];ROOT=REPO/'docs/plany/gibrid';PEER=REPO.parent/'PhD_Vol_trading_gl3v_xgb'
PRICE=PEER/'data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
TICKERS=tuple(sorted(('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')))
BAD=pd.Timestamp('2015-01-20');START=pd.Timestamp('2014-01-01');HISTORY_ALLOWED=False
INPUT=[]
def sha(frame):return hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
def read_prefix(path,columns,axis,end,tickers=False):
 assert HISTORY_ALLOWED and end in ('2016-12-31','2018-12-31')
 pred=(ds.field(axis)>=START)&(ds.field(axis)<pd.Timestamp(end)+pd.Timedelta(days=1))
 if tickers:pred=pred&ds.field('ticker').isin(TICKERS)
 table=ds.dataset(path,format='parquet').to_table(columns=columns,filter=pred,use_threads=False)
 out=table.to_pandas();assert out[axis].ge(START).all() and out[axis].lt(pd.Timestamp(end)+pd.Timedelta(days=1)).all()
 return out

def states(frame,bars,ticker):
 frame=frame.sort_values('date').reset_index(drop=True);dates=pd.DatetimeIndex(frame.date);assert dates.is_unique and dates.is_monotonic_increasing
 stamp=pd.DatetimeIndex(bars.timestamp);assert stamp.is_unique and stamp.is_monotonic_increasing
 assert np.isfinite(bars.close).all() and bars.close.gt(0).all()
 groups={pd.Timestamp(d):part for d,part in bars.groupby(bars.timestamp.dt.normalize(),sort=False)}
 n=len(frame);rv=frame.rv.to_numpy(float);B=np.full(n,np.nan);fallback=B.copy();acc=B.copy();total_up=np.full(n,-1,np.int8);raw=np.full((n,26),np.nan);support=np.zeros(n,bool);reason=[];urows=[]
 positive=[]
 for i,date in enumerate(dates):
  if np.isfinite(rv[i]) and rv[i]>0 and not(ticker=='IRAO' and date==BAD):positive.append(rv[i])
  if positive:fallback[i]=fsum(positive)/len(positive)
  if i>=21:
   w=rv[i-21:i+1];good=np.isfinite(w).all() and (w>0).all() and not(ticker=='IRAO' and BAD in dates[i-21:i+1])
   if good:
    B[i]=float(np.mean(w));a=float(np.mean(w[-5:]));b=float(np.mean(w[:-5]));acc[i]=(a-b)/(a+b)
    R=[int(v) for v in np.rint(w*1e12)];total_up[i]=int(17*sum(R[-5:])>5*sum(R[:-5]))
  why='ok';previous=None;prices=None;day=groups.get(date)
  if i==0:why='no_e'
  elif ticker=='IRAO' and (date==BAD or dates[i-1]==BAD):why='break'
  elif day is None or day.empty:why='no_u_bars'
  else:
   e=groups.get(dates[i-1])
   if e is None or e.empty:why='no_e_bars'
   else:
    lo,hi=core.longest(day.timestamp.to_numpy());prices=day.close.to_numpy()[lo:hi];previous=float(e.close.iloc[-1])
    if len(prices)<3:why='short'
    elif lo!=0:why='not_first'
    else:raw[i],_=core.path_features(prices,previous)
  support[i]=why=='ok' and np.isfinite(B[i]);reason.append(why if why!='ok' else ('ok' if np.isfinite(B[i]) else 'no_B'))
  urows.append(dict(day=date,ticker=ticker,reason=reason[-1],geometry=why=='ok',Bactive=bool(np.isfinite(B[i])),m=0 if prices is None else len(prices)-1,previous=np.nan if previous is None else previous))
 return dict(frame=frame,dates=dates,rv=rv,B=B,fallback=fallback,A=acc,t=total_up,raw=raw,supported=support,rows=urows)

def read_history(end):
 assert HISTORY_ALLOWED and end in ('2016-12-31','2018-12-31')
 refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
 source=read_prefix(PRICE,['ticker','date','rv','jump','bv'],'date',end,True).sort_values(['ticker','date']).reset_index(drop=True)
 assert set(source.ticker)==set(TICKERS) and not source.duplicated(['ticker','date']).any();assert np.isfinite(source[['rv','jump']]).all().all() and source.rv.ge(0).all()
 result={}
 for ticker in TICKERS:
  own=source[source.ticker.eq(ticker)].reset_index(drop=True);digest=sha(own);assert digest==refs.loc[ticker,'source_sha']
  path=PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet');bars=read_prefix(path,['timestamp','open','close'],'timestamp',end).sort_values('timestamp').reset_index(drop=True)
  bar_sha=sha(bars);assert len(bars)==refs.loc[ticker,'rows'] and bar_sha==refs.loc[ticker,'sha256']
  assert set(bars.timestamp.dt.normalize())==set(own.date)
  INPUT.append(dict(end=end,ticker=ticker,source_rows=len(own),bar_rows=len(bars),source_sha=digest,bar_sha=bar_sha));result[ticker]=states(own,bars,ticker)
  print('INPUT593',end,ticker,len(own),len(bars),flush=True)
 return result

def query(history,days,h,with_labels=False):
 days=pd.DatetimeIndex(days);nd=len(days);B=np.full((nd,17),np.nan);active=np.zeros_like(B,bool);supported=active.copy();t=np.full(B.shape,-1,np.int8);R=np.zeros((nd,17,23));T=np.zeros((nd,17,25));C=np.zeros((nd,17,6));source_date=np.full(B.shape,np.datetime64('NaT'),dtype='datetime64[ns]');Y=B.copy();tp=np.full(B.shape,np.datetime64('NaT'),dtype='datetime64[ns]');real=np.zeros_like(B,bool)
 for j,ticker in enumerate(TICKERS):
  state=history[ticker];axis=state['dates'];pos=axis.searchsorted(days,side='left')-1
  if (pos<0).any():raise ValueError('query has no positive-history fallback')
  for i,u in enumerate(pos):
   value=state['B'][u];a=np.isfinite(value);B[i,j]=value if a else state['fallback'][u];assert np.isfinite(B[i,j]) and B[i,j]>0
   active[i,j]=a;t[i,j]=state['t'][u];source_date[i,j]=axis[u].to_datetime64();supported[i,j]=state['supported'][u]
   if supported[i,j]:
    rv=np.array([state['rv'][u]]);rr,tt=core.design(state['raw'][u][None,:],rv,np.array([value]),np.array([state['A'][u]]));R[i,j]=rr[0];T[i,j]=tt[0];C[i,j]=state['raw'][u,20:26]
   if with_labels:
    origin=u+1;target=origin+h
    if origin<len(axis) and axis[origin]==days[i]:
     real[i,j]=True
     if target<len(axis):Y[i,j]=state['rv'][target];tp[i,j]=axis[target].to_datetime64()
 assert (source_date<days.to_numpy()[:,None]).all()
 return dict(days=days,B=B,active=active,supported=supported,t=t,R=R,T=T,C=C,source_date=source_date,**(dict(Y=Y,tp=tp,real=real) if with_labels else {}))
