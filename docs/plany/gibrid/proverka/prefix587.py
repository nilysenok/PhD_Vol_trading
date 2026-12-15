"""K590 physical S01+six-field S02 prefixes for each name/h endpoint."""
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import krug587 as a

def physical(path,fields,axis,date,ticker=None):
 f=ds.field(axis);begin=pd.Timestamp('2014-01-01');pred=(f>=begin)&(f<date);flt=[(axis,'>=',begin),(axis,'<',date)]
 if ticker is not None:pred=pred&(ds.field('ticker')==ticker);flt.append(('ticker','==',ticker))
 x=ds.dataset(path,format='parquet').to_table(columns=fields,filter=pred,use_threads=False).to_pandas()
 y=pd.read_parquet(path,columns=fields,filters=flt)
 pd.testing.assert_frame_equal(x.reset_index(drop=True),y.reset_index(drop=True),check_exact=True)
 assert x[axis].lt(date).all();return x

def run():
 a.EARLY_APPROVED=True;records=[]
 for year in (2016,2018):
  raw=a.read_raw(f'{year}-12-31');source=a.origin.STATES[id(raw)][1];full=a.STATES[id(raw)];p=a.pairs(raw)
  q=p[p.date.dt.year.eq(year)&p.tp.dt.year.eq(year)&p.B.gt(0)&p.rv.ge(0)&p.h.isin(a.H)]
  cases=[]
  for (ticker,h),part in q.groupby(['ticker','h']):
   for edge,date in [('first',part.date.min()),('last',part.date.max())]:cases.append((ticker,h,edge,date))
  cache={}
  for ticker,h,edge,date in cases:
   if (ticker,date) not in cache:
    fields=['ticker','date','rv','jump','bv'];past=physical(a.origin.PRICE,fields,'date',date,ticker).sort_values(['ticker','date']).reset_index(drop=True)
    expected=source[source.ticker.eq(ticker)&source.date.lt(date)][fields].reset_index(drop=True)
    pd.testing.assert_frame_equal(past,expected,check_exact=True)
    path=a.origin.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet')
    bars=physical(path,['timestamp','open','high','low','close','volume'],'timestamp',date)
    tab=a.personal_features(past,bars);pd.testing.assert_frame_equal(tab,full[ticker].loc[tab.index],check_exact=True)
    request=pd.DataFrame(dict(ticker=[ticker],date=[date]));own=a.append({ticker:tab},a.clock.old.control.features(past,request));other=a.append(full,a.clock.old.control.features(raw,request));pd.testing.assert_frame_equal(own,other,check_exact=True)
    cache[ticker,date]=dict(n=len(past),bar_rows=len(bars),source_sha=a.origin.audit.sha(past),bar_sha=a.origin.audit.sha(bars),feature_source=own.feature_source.iloc[0],ready=int(own.x5.notna().iloc[0]))
   records.append(dict(year=year,ticker=ticker,h=h,edge=edge,date=date,**cache[ticker,date]))
  print('PASS physical587',year,len(cases),'endpoint cases',len(cache),'distinct stock prefixes',flush=True)
 pd.DataFrame(records).to_csv(a.ROOT/'proverka/PREFIX_587.csv',index=False,mode='x')
 print('PASS all204 name/h endpoint cases, both axes physically before query',flush=True)
if __name__=='__main__':run()
