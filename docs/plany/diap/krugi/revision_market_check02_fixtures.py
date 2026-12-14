"""New synthetic copy: legitimate C124 warm events, mandatory later warm decisions."""
import pandas as pd
from revision_market_check_fixtures import books as original,TICKERS,DATES


def books(**options):
    result=original(**options)
    for i,tables in result.items():
        p=tables['positions'];b=p.loc[p.ticker=='AFLT'];warm=b.loc[b.vremya<pd.Timestamp('2015-01-01')];source=warm.loc[(warm.vremya.dt.hour*60+warm.vremya.dt.minute)==1060].iloc[-1];signal=source.vremya+pd.Timedelta(minutes=10);sid=f'warm:{i}:AFLT'
        e=dict(ticker='AFLT',bar=int(source.bar),source_id=sid,signal_time=signal,signal_start=source.vremya,signal_date=signal.normalize(),reason='ready',strategy='S5' if i in (0,2,4,6,8,9) else 'S6')
        tables['events']=pd.concat([tables['events'],pd.DataFrame([e])],ignore_index=True).sort_values(['ticker','signal_time']).reset_index(drop=True)
        if i>=4:
            d=dict(ticker='AFLT',bar=int(source.bar),source_id=sid,decision_time=signal,selected=False,reason='warmup',action='source');tables['decisions']=pd.concat([tables['decisions'],pd.DataFrame([d])],ignore_index=True).astype({'selected':bool})
    return result
