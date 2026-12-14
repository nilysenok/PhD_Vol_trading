"""Independent K357–359 intraday variance and turnover profile residual cosines."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (354,355,356)}
metrics.old.RULES.update(RULES)

def label_source(end):
 return pd.read_parquet(LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','<=',pd.Timestamp(end))])


APPROVED=False


def daily(raw):
 p=raw.copy();minute=p.timestamp.dt.hour*60+p.timestamp.dt.minute
 p=p.loc[minute.between(600,1100)].copy();p['date']=p.timestamp.dt.normalize();p['minute']=p.timestamp.dt.hour*60+p.timestamp.dt.minute
 invalid=p.timestamp.duplicated(keep=False)|(p.timestamp!=p.date+pd.to_timedelta(p.minute,unit='m'))
 invalid|=~np.isfinite(p.volume)|p.volume.lt(0)
 invalid_dates=set(p.loc[invalid,'date']);p=p.loc[~p.date.isin(invalid_dates)].copy()
 prices=p[['open','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
 p['s']=np.log(p.close/p.open)**2;p['cash']=p.close*p.volume
 s=p.pivot(index='date',columns='minute',values='s').reindex(columns=np.arange(600,1101,10)).dropna()
 cash=p.pivot(index='date',columns='minute',values='cash').reindex(columns=np.arange(600,1101,10)).dropna()
 good=s.index.intersection(cash.index);s=s.loc[good];cash=cash.loc[good]
 admitted=(s.sum(axis=1)>0)&(cash.sum(axis=1)>0);s=s.loc[admitted];cash=cash.loc[admitted]
 shares=s.div(s.sum(axis=1),axis=0);activity=cash.div(cash.sum(axis=1),axis=0)
 P=(shares-shares.shift().rolling(63).mean()).to_numpy()
 V=(activity-activity.shift().rolling(63).mean()).to_numpy()
 result=pd.DataFrame(index=s.index)
 for n,left,right in [(354,P,V),(355,P[:,1:],V[:,:-1]),(356,P[:,:-1],V[:,1:])]:
  denominator=np.sqrt(np.sum(left*left,axis=1)*np.sum(right*right,axis=1))
  values=np.full(len(P),np.nan);valid=np.isfinite(denominator)&(denominator>0)
  values[valid]=np.sum(left[valid]*right[valid],axis=1)/denominator[valid]
  assert (np.abs(values[np.isfinite(values)])<=1+1e-12).all()
  result[n]=values
 return result


def market_history(raw):
 out={}
 for n in (354,355,356):
  p=raw[['ticker','date',n]].copy();p=p.loc[np.isfinite(p[n])]
  p['market']=p.groupby('date')[n].transform('median');count=p.groupby('date')[n].transform('count')
  p=p.loc[count.ge(12)].copy();p['personal']=p[n]-p.market;p['joint']=p.market*p.personal
  out[n]=p[['ticker','date','market','personal','joint']]
 return out


def features(query,h,n,history):
 p=history[n];output=np.zeros((len(query),3));source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  g=p.loc[p.ticker.eq(ticker)].sort_values('date')
  if g.empty:continue
  means=g[['market','personal','joint']].rolling(h,min_periods=h).mean().to_numpy()
  days=g.date.to_numpy();pos=np.searchsorted(days,query.iloc[ix].date.to_numpy(),side='left')-1
  valid=pos>=0;rows=ix[valid];at=pos[valid];source[rows]=days[at]
  fresh=((query.iloc[rows].date.to_numpy()-days[at])/np.timedelta64(1,'D')<=7)&np.isfinite(means[at]).all(axis=1)
  output[rows[fresh]]=means[at[fresh]]
 return output,source


from functools import lru_cache
@lru_cache(None)
def history(period):
 assert APPROVED, 'Parent forecast admission and --approved required'
 spec=importlib.util.spec_from_file_location('checked111bars',Path(__file__).with_name('krugi111_113.py'))
 bars=importlib.util.module_from_spec(spec);spec.loader.exec_module(bars)
 end=bars.ENDS[period];assert pd.Timestamp(end)<=pd.Timestamp('2026-02-03')
 blocks=[]
 for ticker in bars.TICKERS:
  raw=pd.read_parquet(bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','close','volume'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))])
  assert raw.timestamp.lt(pd.Timestamp(end)+pd.Timedelta(days=1)).all()
  p=daily(raw).reset_index();p['ticker']=ticker;blocks.append(p)
 return market_history(pd.concat(blocks,ignore_index=True))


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
 x,source=features(base,h,n,history(period));fit=base.copy();fit['F']=base[BASE]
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


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');p.add_argument('--approved',action='store_true');args=p.parse_args();APPROVED=args.approved;assert APPROVED
 for n in args.n or RULES:audit(n,not args.no_benchmarks);channels(n)
