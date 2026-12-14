"""Independent K396–398 strictly past intraday beta and normalized risk channels."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (393,394,395)}
metrics.old.RULES.update(RULES)

def label_source(end):
 return pd.read_parquet(LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','<=',pd.Timestamp(end))])


APPROVED=False
from functools import lru_cache
BETA_DIAGNOSTICS=[]


def market(wide,ticker):
 values=wide.where(np.isfinite(wide));own=values[ticker];others=values.drop(columns=ticker)
 count=others.count(axis=1);mean=others.mean(axis=1).where(count.ge(12))
 return pd.DataFrame({'r':own,'m':mean})


def full_pairs(pair):
 p=pair.copy();p['date']=p.index.normalize();p['minute']=p.index.hour*60+p.index.minute
 p=p.loc[p.minute.between(600,1100)]
 bad=p.index.duplicated(keep=False)|(p.index!=p.index.normalize()+pd.to_timedelta(p.minute,unit='m'))
 bad_dates=set(p.loc[bad,'date']);p=p.loc[~p.date.isin(bad_dates)]
 R=p.pivot(index='date',columns='minute',values='r').reindex(columns=np.arange(600,1101,10))
 M=p.pivot(index='date',columns='minute',values='m').reindex(columns=np.arange(600,1101,10))
 good=np.isfinite(R).all(axis=1)&np.isfinite(M).all(axis=1)
 return R.loc[good],M.loc[good]


def coefficients(past_r,past_m,n):
 assert past_r.shape==past_m.shape==(22,51)
 numerator=np.sum(past_r*past_m);denominator=np.sum(past_m*past_m)
 common=numerator/denominator if denominator>0 else 0.
 if n==393:return common,common,np.nan
 threshold=0. if n==394 else float(np.median(np.abs(past_m)))
 mask=(past_m<0) if n==394 else (np.abs(past_m)>threshold)
 betas=[]
 for selected in (mask,~mask):
  den=np.sum(past_m[selected]**2)
  betas.append(np.sum(past_r[selected]*past_m[selected])/den if den>0 else common)
 return betas[0],betas[1],threshold


def raw_channels(R,M,n):
 dates=R.index;rr=np.ascontiguousarray(R.to_numpy());mm=np.ascontiguousarray(M.to_numpy());rows=[];details=[]
 for j in range(22,len(R)):
  old_r=rr[j-22:j];old_m=mm[j-22:j]
  bA,bB,threshold=coefficients(old_r,old_m,n)
  denominator=np.mean(np.sum(old_r*old_r,axis=1))
  details.append(dict(date=dates[j],window_first=dates[j-22],window_last=dates[j-1],betaA=bA,betaB=bB,threshold=threshold,denominator=denominator))
  if denominator<=0:continue
  if n==393:beta=np.full(51,bA)
  elif n==394:beta=np.where(mm[j]<0,bA,bB)
  else:beta=np.where(np.abs(mm[j])>threshold,bA,bB)
  f=beta*mm[j];e=rr[j]-f
  parts=np.array([np.sum(f*f),np.sum(e*e),2*np.sum(f*e)])
  np.testing.assert_allclose(parts.sum(),np.sum(rr[j]*rr[j]),rtol=1e-12,atol=1e-14)
  rows.append((dates[j],*(parts/denominator)))
 result=pd.DataFrame(rows,columns=['date','x1','x2','x3']).set_index('date')
 return result,pd.DataFrame(details)


def centered(frame):return (frame-frame.shift().rolling(63).median()).dropna()


def query_features(query,h,data):
 out=np.zeros((len(query),3));source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  frame=data.get(ticker)
  if frame is None or frame.empty:continue
  means=frame.rolling(h,min_periods=h).mean().to_numpy();dates=frame.index.to_numpy()
  pos=np.searchsorted(dates,query.iloc[ix].date.to_numpy(),side='left')-1
  valid=pos>=0;rows=ix[valid];at=pos[valid];source[rows]=dates[at]
  good=np.isfinite(means[at]).all(axis=1)&((query.iloc[rows].date.to_numpy()-dates[at])/np.timedelta64(1,'D')<=7)
  out[rows[good]]=np.clip(means[at[good]],-2,2)
 return out,source


@lru_cache(None)
def read_market(period):
 assert APPROVED, 'Forecast admission required'
 spec=importlib.util.spec_from_file_location('checked111bars',Path(__file__).with_name('krugi111_113.py'))
 bars=importlib.util.module_from_spec(spec);spec.loader.exec_module(bars)
 end=bars.ENDS[period];assert pd.Timestamp(end)<=pd.Timestamp('2026-02-03')
 columns=[]
 for ticker in bars.TICKERS:
  raw=pd.read_parquet(bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))])
  assert raw.timestamp.lt(pd.Timestamp(end)+pd.Timedelta(days=1)).all()
  minute=raw.timestamp.dt.hour*60+raw.timestamp.dt.minute;raw=raw.loc[minute.between(600,1100)]
  assert not raw.timestamp.duplicated().any()
  prices=raw[['open','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
  values=np.log(raw.close.to_numpy()/raw.open.to_numpy());assert np.isfinite(values).all()
  columns.append(pd.Series(values,index=raw.timestamp,name=ticker))
 return pd.concat(columns,axis=1).sort_index()


@lru_cache(None)
def history(period,n):
 wide=read_market(period);out={}
 for ticker in wide.columns:
  R,M=full_pairs(market(wide,ticker));channels,diagnostics=raw_channels(R,M,n)
  assert diagnostics.empty or (diagnostics.window_last<diagnostics.date).all()
  if not diagnostics.empty:
   diagnostics['ticker']=ticker;diagnostics['period']=period;diagnostics['round']=n;BETA_DIAGNOSTICS.append(diagnostics)
  out[ticker]=centered(channels)
 return out


spec=importlib.util.spec_from_file_location('checked165slopes',Path(__file__).with_name('krugi165_167.py'))
slopes=importlib.util.module_from_spec(spec);spec.loader.exec_module(slopes)


def forecast(p,W):
 W=np.asarray(W,float)
 return p.C*(p.M*(W*p.f_harj+(1-W)*p.L)+p.D)

def forecasts(period,h,n):
 base=old.frozen(period,h).copy();out={}
 frozen=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
 pd.testing.assert_frame_equal(base[['ticker','date','tp','rv']],frozen[['ticker','date','tp','rv']],check_exact=True)
 for col in ('C','M','L','w','D','state','f_harj',BASE):
  np.testing.assert_allclose(base[col],frozen[col],rtol=1e-12,atol=1e-14);base[col]=frozen[col].to_numpy()
 x,source=query_features(base,h,history(period,n));fit=base.copy();fit['F']=base[BASE]
 for rule in RULES[n]:
  p=base.copy();p[['x1','x2','x3']]=x;p['source_date']=source
  p['B'],beta=slopes.regression(fit,x,int(rule[1:]));p[['b1','b2','b3']]=beta
  p[f'H{n}_{rule}']=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  stored=pd.read_parquet(DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet',columns=['source_date'])
  pd.testing.assert_series_equal(p.source_date,stored.source_date,check_names=False,check_exact=True)
  out[rule]=p
 return out


def channels(n):
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv');assert len(stored)==9
 for h in (1,5,22):
  p=forecasts('T2019',h,n)['P22'];row=stored.loc[stored.h.eq(h)]
  assert row.channel.tolist()==['x1','x2','x3']
  x=p[['x1','x2','x3']].to_numpy();b=p[['b1','b2','b3']].to_numpy()
  np.testing.assert_allclose(row.mean_x.to_numpy(),np.abs(x).mean(axis=0),rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(row.mean_abs.to_numpy(),np.abs(x*b).mean(axis=0),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'all3h mean(abs(x))/mean(abs(x*b)) before clipping',flush=True)


def export_beta(frames,write_full=False):
 import hashlib
 all_rows=pd.concat(frames,ignore_index=True);summary=[];sample=[]
 for (n,period,ticker),part in all_rows.groupby(['round','period','ticker'],sort=True):
  part=part.copy()
  for col in ('date','window_first','window_last'):part[col]=pd.to_datetime(part[col])
  assert (part.window_last<part.date).all()
  canonical=part.to_csv(index=False,float_format='%.17g',date_format='%Y-%m-%d').encode()
  summary.append(dict(round=n,period=period,ticker=ticker,rows=len(part),first=str(part.date.min().date()),last=str(part.date.max().date()),
       strict_past=True,past_sessions=22,bars_per_session=51,sha256=hashlib.sha256(canonical).hexdigest()))
  sample.append(pd.concat([part.head(2),part.tail(2)]).drop_duplicates())
 pd.DataFrame(summary).to_csv(ROOT/'proverka/PIT_BETA_393_395_CHECK.csv',index=False)
 pd.concat(sample,ignore_index=True).to_csv(ROOT/'proverka/PIT_BETA_393_395_SAMPLE.csv',index=False)
 if write_full:all_rows.to_csv(ROOT/'proverka/PIT_BETA_393_395.csv',index=False)


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--write-full-beta',action='store_true');p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--approved',action='store_true');args=p.parse_args();APPROVED=args.approved;assert APPROVED
 for n in args.n or RULES:
  assert (ROOT/f'krug_{n}/REZ.csv').exists(),'No evaluation before published REZ'
  audit(n,not args.no_benchmarks);channels(n)
 export_beta(BETA_DIAGNOSTICS,args.write_full_beta)
