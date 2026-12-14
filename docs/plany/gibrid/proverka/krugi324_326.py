"""Independent K327–329 fresh common-date RVI divergence features."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
q=importlib.util.spec_from_file_location('checked66labels',Path(__file__).with_name('krugi66_71.py'))
labels=importlib.util.module_from_spec(q);q.loader.exec_module(labels);LABEL_PATH=labels.prev.PRICE
RULES={n:('P5','P22','P63') for n in (324,325,326)}
metrics.old.RULES.update(RULES)

def label_source(end):
 return pd.read_parquet(LABEL_PATH,columns=['ticker','date','rv','jump'],filters=[('date','<=',pd.Timestamp(end))])


def common_history(raw,daily):
 assert not raw.duplicated(['ticker','date']).any()
 tickers=sorted(raw.ticker.unique());assert len(tickers)==17
 panel=raw.pivot(index='date',columns='ticker',values='rv').reindex(columns=tickers)
 valid=np.isfinite(panel).all(axis=1)&panel.gt(0).all(axis=1)
 panel=panel.loc[valid].sort_index();dates=panel.index.intersection(daily.index).sort_values()
 panel=panel.loc[dates];r=daily.loc[dates,'r'];median=panel.median(axis=1)
 y=2*np.log(r)-np.log(median)
 u=y-y.shift(1).rolling(22,min_periods=22).median();v=y.diff();acc=v.diff()
 own=np.log(panel.div(median,axis=0));q=own-own.shift(1).rolling(22,min_periods=22).median()
 good=u.notna()&v.notna()&acc.notna()
 gaps=pd.Series(dates,index=dates).diff().dt.days
 good&=gaps.le(7)&gaps.shift(1).le(7)
 return dict(dates=dates,u=u.to_numpy(),v=v.to_numpy(),a=acc.to_numpy(),q=q,good=good.to_numpy())


def features(query,history,n):
 index=history['dates'];pos=index.searchsorted(query.date,side='left')-1
 source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');out=np.zeros((len(query),3))
 present=pos>=0;source[present]=index.to_numpy()[pos[present]]
 eligible=present.copy();eligible[present]&=history['good'][pos[present]]
 eligible[present]&=((query.date.to_numpy()[present]-source[present])/np.timedelta64(1,'D')<=7)
 at=np.flatnonzero(eligible);j=pos[at]
 u,v,acc=(history[c][j] for c in ('u','v','a'))
 if n==324:values=np.column_stack([u,v,acc])
 elif n==325:values=np.column_stack([np.maximum(u,0),np.minimum(u,0),np.where(u*v>0,np.sign(u)*np.abs(v),0)])
 else:
  assert n==326
  col=history['q'].columns.get_indexer(query.iloc[at].ticker);assert (col>=0).all()
  q=history['q'].to_numpy()[j,col];values=np.column_stack([u*q,v*q,acc*q])
 out[at]=np.clip(values,-2,2)
 assert np.isfinite(out).all()
 return out,source


from functools import lru_cache
@lru_cache(None)
def history(period):
 spec=importlib.util.spec_from_file_location('checked108RVI',Path(__file__).with_name('krugi108_110.py'))
 rvi=importlib.util.module_from_spec(spec);spec.loader.exec_module(rvi)
 raw=label_source(rvi.ENDS[period])
 return common_history(raw,rvi.observed(period))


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
 x,source=features(base,history(period),n);fit=base.copy();fit['F']=base[BASE]
 for rule in RULES[n]:
  p=base.copy();p[['x1','x2','x3']]=x;p['source_date']=source
  p['B'],beta=slopes.regression(fit,x,int(rule[1:]));p[['b1','b2','b3']]=beta
  p[f'H{n}_{rule}']=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(p.B)+p.D)
  stored=pd.read_parquet(DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet',columns=['source_date'])
  pd.testing.assert_series_equal(p.source_date,stored.source_date,check_names=False,check_exact=True)
  out[rule]=p
 return out


def channels(n):
 p=forecasts('T2019',22,n)['P22']
 parts=p[['x1','x2','x3']].to_numpy()*p[['b1','b2','b3']].to_numpy()
 stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv')
 assert stored.channel.tolist()==['x1','x2','x3']
 np.testing.assert_allclose(stored.mean_abs.to_numpy(),np.abs(parts).mean(axis=0),rtol=1e-12,atol=1e-14)
 print('PASS CHANNELS',n,'three abs(x*b) mean before clipping',flush=True)


def audit(n,benchmarks=True):
 metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
 metrics.old.rmse_comparison(n)
 if benchmarks:
  for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
 p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
 for n in args.n or RULES:audit(n,not args.no_benchmarks);channels(n)
