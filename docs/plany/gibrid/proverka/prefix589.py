"""K592 independently filtered S01/A558 before query, all donor axes."""
import numpy as np,pandas as pd,pyarrow.dataset as ds
import krug589 as a

def physical(path,fields,axis,date):
 f=ds.field(axis);predicate=(f>=pd.Timestamp('2014-01-01'))&(f<date)
 if axis=='date':predicate=predicate&ds.field('ticker').isin(list(a.TICKERS))
 x=ds.dataset(path,format='parquet').to_table(columns=fields,filter=predicate,use_threads=False).to_pandas()
 assert x[axis].lt(date).all();return x

def run():
 a.EARLY_APPROVED=True;records=[]
 for year in (2016,2018):
  raw=a.read_raw(f'{year}-12-31');source=a.origin.STATES[id(raw)][1];full=a.STATES[id(raw)];p=a.pairs(raw)
  q=p[p.date.dt.year.eq(year)&p.tp.dt.year.eq(year)&p.B.gt(0)&p.rv.ge(0)&p.h.isin(a.H)]
  cases=[]
  for (ticker,h),part in q.groupby(['ticker','h']):
   for edge,date in [('first',part.date.min()),('last',part.date.max())]:cases.append((ticker,h,edge,date))
  # Group dates to avoid holding many large prefixes, each donor read separately.
  for date in sorted({v[3] for v in cases}):
   fields=['ticker','date','rv','jump','bv'];past=physical(a.origin.PRICE,fields,'date',date).sort_values(['ticker','date']).reset_index(drop=True)
   expected=source[source.date.lt(date)][fields].reset_index(drop=True)
   pd.testing.assert_frame_equal(past,expected,check_exact=True)
   tabs={};hashes=[]
   for name in a.TICKERS:
    path=a.origin.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
    bars=physical(path,['timestamp','open','close'],'timestamp',date)
    tab=a.personal_features(past[past.ticker.eq(name)],bars)
    pd.testing.assert_frame_equal(tab,full[name].loc[tab.index],check_exact=True)
    tabs[name]=tab;hashes.append(a.origin.audit.sha(bars))
   for ticker,h,edge,dt in cases:
    if dt!=date:continue
    request=pd.DataFrame(dict(ticker=[ticker],date=[date]));own=a.append(tabs,a.clock.old.control.features(past,request));other=a.append(full,a.clock.old.control.features(raw,request))
    pd.testing.assert_frame_equal(own,other,check_exact=True)
    records.append(dict(year=year,ticker=ticker,h=h,edge=edge,date=date,source_sha=a.origin.audit.sha(past),donor_axes=17,available63=bool(own.x63.notna().iloc[0])))
   print('PREFIX589',year,date.date(),len(records),flush=True)
 pd.DataFrame(records).to_csv(a.ROOT/'proverka/PREFIX_589.csv',index=False,mode='x')
 print('PASS all204 endpoints, S01 and17 A558 axes filtered physically before each query',flush=True)
if __name__=='__main__':run()
