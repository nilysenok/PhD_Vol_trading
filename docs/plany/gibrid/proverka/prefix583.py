"""Physically truncate both allowed sources before validation queries, K586.19."""
import hashlib
import pandas as pd
import numpy as np
import pyarrow.dataset as ds
import krug583 as a

def run():
    a.EARLY_APPROVED=True
    records=[]
    for year in (2016,2018):
        raw=a.read_raw(f'{year}-12-31');source=a.origin.STATES[id(raw)][1];full=a.STATES[id(raw)]
        dates=sorted(raw.loc[raw.date.dt.year.eq(year),'date'].unique())
        for date in (pd.Timestamp(dates[0]),pd.Timestamp(dates[-1])):
            # Both Arrow readers inside audit.read physically filter timestamp before s.
            end=str((date-pd.Timedelta(days=1)).date());st={}
            fields=['ticker','date','rv','jump','bv'];begin=pd.Timestamp('2014-01-01');f=ds.field('date')
            pastsource=ds.dataset(a.origin.PRICE,format='parquet').to_table(columns=fields,filter=(f>=begin)&(f<date)&ds.field('ticker').isin(list(a.TICKERS)),use_threads=False).to_pandas().sort_values(['ticker','date']).reset_index(drop=True)
            panel2=pd.read_parquet(a.origin.PRICE,columns=fields,filters=[('date','>=',begin),('date','<',date),('ticker','in',list(a.TICKERS))]).sort_values(['ticker','date']).reset_index(drop=True)
            pd.testing.assert_frame_equal(pastsource,panel2,check_exact=True)
            pd.testing.assert_frame_equal(pastsource,source.loc[source.date.lt(date),fields].reset_index(drop=True),check_exact=True)
            assert pastsource.date.lt(date).all()
            for ticker in a.TICKERS:
                path=a.origin.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet')
                fields=['timestamp','open','close'];axis=ds.field('timestamp');begin=pd.Timestamp('2014-01-01')
                b=ds.dataset(path,format='parquet').to_table(columns=fields,filter=(axis>=begin)&(axis<date),use_threads=False).to_pandas()
                second=pd.read_parquet(path,columns=fields,filters=[('timestamp','>=',begin),('timestamp','<',date)])
                pd.testing.assert_frame_equal(b.reset_index(drop=True),second.reset_index(drop=True),check_exact=True)
                assert b.timestamp.lt(date).all()
                tab=a.personal_features(pastsource[pastsource.ticker.eq(ticker)],b)
                pd.testing.assert_frame_equal(tab,full[ticker].loc[tab.index],check_exact=True)
                st[ticker]=tab
                query=pd.DataFrame(dict(ticker=[ticker],date=[date]));x=a.append(st,query);z=a.append(full,query)
                pd.testing.assert_frame_equal(x,z,check_exact=True)
                records.append(dict(year=year,query=date,ticker=ticker,rows=len(tab),bar_rows=len(b),bar_sha=a.origin.audit.sha(b),source_sha=a.origin.audit.sha(pastsource[pastsource.ticker.eq(ticker)]),source_date=x.feature_source.iloc[0],ready=int(x.x5.notna().iloc[0])))
            print('PASS physical two-source prefix',year,str(date.date()),flush=True)
    pd.DataFrame(records).to_csv(a.ROOT/'proverka/PREFIX_583_PHYSICAL.csv',index=False,mode='x')
    print('PASS',len(records),'physical stock prefixes; all earlier signal states and queried bits exact',flush=True)
if __name__=='__main__':run()
