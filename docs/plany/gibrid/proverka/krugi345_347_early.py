"""Independent early-only feature choice K348–350. No full or2019 metrics."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import json
import numpy as np
import pandas as pd


def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

states=load('krugi66_71');robust=load('krugi129_131');bars=load('krugi111_113')
ROOT=states.ROOT;BASE=states.BASE;EXTRA=['x1','x2','x3']


def daily(raw):
 p=raw.copy();minute=p.timestamp.dt.hour*60+p.timestamp.dt.minute
 p=p.loc[minute.between(600,1100)].copy();p['day']=p.timestamp.dt.normalize();p['minute']=p.timestamp.dt.hour*60+p.timestamp.dt.minute
 bad=p.timestamp.duplicated(keep=False)|(p.timestamp!=p.day+pd.to_timedelta(p.minute,unit='m'))
 invalid=set(p.loc[bad,'day']);p=p.loc[~p.day.isin(invalid)].copy()
 prices=p[['open','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all()
 p['r']=np.log(p.close/p.open)
 grid=p.pivot(index='day',columns='minute',values='r').reindex(columns=np.arange(600,1101,10)).dropna()
 s=grid**2;weights=s.div(s.sum(axis=1),axis=0).dropna();t=np.arange(51)/50
 m=(weights*t).sum(axis=1)
 width=np.sqrt((weights*(t[None,:]-m.to_numpy()[:,None])**2).sum(axis=1))
 result=pd.DataFrame({'center':m,'width':width,'peak':weights.max(axis=1)})
 result.index.name='date';return result


def centered(raw):
 blocks=[]
 for ticker,g in raw.groupby('ticker',sort=False):
  g=g.sort_values('date').copy();values=g[['center','width','peak']]
  g[['center','width','peak']]=values-values.shift(1).rolling(63,min_periods=63).median()
  blocks.append(g)
 p=pd.concat(blocks,ignore_index=True);result={}
 for name in ('center','width','peak'):
  q=p[['ticker','date',name]].copy();q['market']=q.groupby('date')[name].transform('median')
  count=q.groupby('date')[name].transform('count')
  q=q.loc[count.ge(12)&np.isfinite(q[name])&np.isfinite(q.market)].copy()
  q['personal']=q[name]-q.market;q['joint']=q.market*q.personal
  result[name]=q[['ticker','date','market','personal','joint']]
 return result


def query_features(query,h,n,history):
 coordinates={345:'market',346:'personal',347:'joint'};name=coordinates[n];pieces=[];sources=[]
 for measure in ('center','width','peak'):
  history_part=history[measure];values=np.zeros(len(query));source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
  for ticker,ix in query.groupby('ticker',sort=False).indices.items():
   g=history_part.loc[history_part.ticker.eq(ticker)].sort_values('date')
   if g.empty:continue
   days=g.date.to_numpy();means=g[name].rolling(h,min_periods=h).mean().to_numpy()
   pos=np.searchsorted(days,query.iloc[ix].date.to_numpy(),side='left')-1
   available=pos>=0;rows=ix[available];at=pos[available];source[rows]=days[at]
   good=np.isfinite(means[at])&((query.iloc[rows].date.to_numpy()-days[at])/np.timedelta64(1,'D')<=7)
   values[rows[good]]=means[at[good]]
  pieces.append(values);sources.append(source)
 for source in sources[1:]:
  assert ((source==sources[0])|(pd.isna(source)&pd.isna(sources[0]))).all()
 return np.column_stack(pieces),sources[0]


@lru_cache(None)
def read_history(end):
 assert pd.Timestamp(end)<=pd.Timestamp('2026-02-03')
 pieces=[]
 for ticker in bars.TICKERS:
  raw=pd.read_parquet(bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))])
  assert raw.timestamp.lt(pd.Timestamp(end)+pd.Timedelta(days=1)).all()
  p=daily(raw).reset_index();p['ticker']=ticker;pieces.append(p)
 return centered(pd.concat(pieces,ignore_index=True))


@lru_cache(None)
def history(end):
 assert end in ('2016-12-31','2018-12-31')
 return read_history(end)

@lru_cache(None)
def panel(end,h,n):
 p=states.training(end,h).copy();p=p.loc[p.date.ge('2014-01-01')].reset_index(drop=True)
 x,source=query_features(p,h,n,history(end));p[EXTRA]=x;p['source_date']=source
 assert p.tp.le(end).all() and p.date.le(end).all()
 assert (pd.isna(source)|(source<p.date.to_numpy())).all()
 return p


def split(p,year):
 first=pd.Timestamp(f'{year}-01-01');last=pd.Timestamp(f'{year}-12-31')
 train=p.loc[p.date.lt(first)&p.tp.lt(first)].copy()
 valid=p.loc[p.date.between(first,last)&p.tp.between(first,last)].copy()
 assert train.tp.max()<valid.date.min()
 return train,valid


def prediction(frame,model):
 x,_,_=robust.design(frame,model['columns'],np.asarray(model['mean']),np.asarray(model['scale']))
 return frame.B.to_numpy()*np.exp(np.einsum('ij,j->i',x,np.asarray(model['beta'])))


def m17(frame,forecast):
 ratio=frame.y.to_numpy()/forecast;loss=ratio-np.log(ratio)-1
 return float(pd.Series(loss).groupby(frame.ticker.to_numpy()).mean().mean())


def standardize(raw,mean,scale,enabled):
 if not enabled:return np.zeros_like(raw)
 x=np.clip((raw-mean)/scale,-5,5);x[np.all(raw==0,axis=1)]=0
 return x


def compute():
 records=[]
 for period,year in [('full',2016),('T2019',2018)]:
  end=f'{year}-12-31'
  for h in (1,5,22):
   p0=panel(end,h,345);tr0,va0=split(p0,year);base=robust.fit(tr0,[]);base_score=m17(va0,prediction(va0,base))
   for n in (345,346,347):
    p=panel(end,h,n);tr,va=split(p,year);extended=robust.fit(tr,EXTRA)
    score=m17(va,prediction(va,extended));mean=tr[EXTRA].to_numpy().mean(axis=0);scale=tr[EXTRA].to_numpy().std(axis=0);scale[scale<1e-10]=1.
    record=dict(period=period,year=year,h=h,round=n,enabled=score<base_score,base_m17=base_score,extra_m17=score,
       mean=mean.tolist(),scale=scale.tolist(),train_n=len(tr),valid_n=len(va),first_val=str(va.date.min().date()),train_last_date=str(tr.date.max().date()),train_last_tp=str(tr.tp.max().date()),
       models=dict(base={k:(v.tolist() if isinstance(v,np.ndarray) else str(v.date()) if isinstance(v,pd.Timestamp) else v) for k,v in base.items()},
                   extra={k:(v.tolist() if isinstance(v,np.ndarray) else str(v.date()) if isinstance(v,pd.Timestamp) else v) for k,v in extended.items()}))
    records.append(record);print('EARLY',period,h,n,base_score,score,'enabled',record['enabled'],flush=True)
 Path(__file__).with_name('CHOICE_345_INDEPENDENT.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
 return records


def compare(records):
 import hashlib
 path=ROOT/'early_345/CHOICE.json';stored=json.loads(path.read_text());maximum=0.
 for r in records:
  item=stored[r['period']][str(r['h'])][str(r['round'])]
  assert r['enabled']==item['active']
  assert r['train_n']==item['ntrain'] and r['valid_n']==item['nval']
  assert r['train_last_tp']==item['last_train'] and r['first_val']==item['first_val']
  np.testing.assert_allclose(r['mean'],item['mean'],rtol=2e-12,atol=2e-13)
  np.testing.assert_allclose(r['scale'],item['scale'],rtol=2e-12,atol=2e-13)
  np.testing.assert_allclose([r['base_m17'],r['extra_m17']],[item['base'],item['augmented']],rtol=2e-6,atol=2e-7)
  maximum=max(maximum,abs(r['base_m17']-item['base']),abs(r['extra_m17']-item['augmented']))
 print('PASS18 early choices strict flags,dates,counts,means/scales;max score delta',maximum,flush=True)
 report=dict(status='PASS',choices=18,maximum_validation_difference=maximum,choice_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  no_evaluation_metrics=True,training_ends=['2015-12-31','2017-12-31'],validation_years=[2016,2018])
 Path(__file__).with_name('EARLY_345_347_CHECK.json').write_text(json.dumps(report,indent=2)+'\n')
 return stored


if __name__=='__main__':compare(compute())
