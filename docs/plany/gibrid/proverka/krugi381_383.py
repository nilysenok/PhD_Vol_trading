"""Independent K384–386 causal multiscale RV contrasts and direct persistence pairs."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (381,382,383)}
metrics.old.RULES.update(RULES)

def label_source(end):
 return pd.read_parquet(LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','<=',pd.Timestamp(end))])


APPROVED=False
from functools import lru_cache
CALENDAR=[]


def contrasts(raw,n):
 p=raw.loc[raw.date.ge('2014-01-01'),['ticker','date','rv','jump']].copy()
 assert not p.duplicated(['ticker','date']).any()
 tickers=sorted(p.ticker.unique());assert len(tickers)==17
 finite=np.isfinite(p[['rv','jump']]).all(axis=1)&p.rv.gt(0)&p.jump.ge(0)&p.jump.le(p.rv)
 valid=p.assign(valid=finite).groupby('date').agg(total=('ticker','nunique'),valid=('valid','sum'))
 days=valid.index[valid.total.eq(17)&valid.valid.eq(17)]
 rv=p.pivot(index='date',columns='ticker',values='rv').reindex(index=days,columns=tickers)
 jump=p.pivot(index='date',columns='ticker',values='jump').reindex(index=days,columns=tickers)
 V=rv.shift().rolling(22).median()
 if n==381:y=np.log1p((rv-jump)/V)
 elif n==382:y=np.log1p(jump/V)
 else:
  assert n==383;y=np.log(rv/V);y=y.sub(y.median(axis=1),axis=0)
 result={}
 for ticker in tickers:
  z=y[ticker].dropna();M4=z.rolling(4).mean();M16=z.rolling(16).mean();M64=z.rolling(64).mean()
  out=pd.DataFrame({'y':z,'slow':M64,'D1':z-M4,'D2':M4-M16,'D3':M16-M64}).dropna()
  np.testing.assert_allclose(out.slow+out.D1+out.D2+out.D3,out.y,rtol=1e-12,atol=1e-14)
  result[ticker]=out
 return result,days


def pair_features(query,h,data):
 output=np.zeros((len(query),3));source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  g=data.get(ticker)
  if g is None or g.empty:continue
  dates=g.index.to_numpy();values=g[['D1','D2','D3']].to_numpy()
  pos=np.searchsorted(dates,query.iloc[ix].date.to_numpy(),side='left')-1
  available=pos>=0;rows=ix[available];at=pos[available];source[rows]=dates[at]
  for i,j in zip(rows,at):
   if j<h+251 or (query.date.iloc[i]-pd.Timestamp(dates[j])).days>7:continue
   previous=values[j-251-h:j+1-h];current=values[j-251:j+1]
   assert previous.shape==current.shape==(252,3) and np.isfinite(previous).all() and np.isfinite(current).all()
   rho=np.sum(previous*current,axis=0)/(1+np.sum(previous*previous,axis=0))
   output[i]=rho*values[j]
 return output,source


@lru_cache(None)
def history(period,n):
 assert APPROVED, 'Forecast admission required'
 end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
 assert pd.Timestamp(end)<=pd.Timestamp('2026-02-03')
 raw=labels.source(end);assert raw.date.le(end).all()
 result,days=contrasts(raw,n)
 CALENDAR.append(dict(period=period,round=n,full_dates=len(days),first_full=str(days.min().date()),last_full=str(days.max().date()),
       D_dates=len(result[sorted(result)[0]]),first_D=str(result[sorted(result)[0]].index.min().date())))
 return result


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
 x,source=pair_features(base,h,history(period,n));fit=base.copy();fit['F']=base[BASE]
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
 for n in args.n or RULES:
  assert (ROOT/f'krug_{n}/REZ.csv').exists(),'No evaluation before published REZ'
  audit(n,not args.no_benchmarks);channels(n)
 pd.DataFrame(CALENDAR).to_csv(ROOT/'proverka/CALENDAR_381_383.csv',index=False)
