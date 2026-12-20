"""One fixed 17-symbol weekly fixture from POWER06 and DECISION06."""
from dataclasses import replace
from datetime import date,timedelta
from functools import lru_cache

import pandas as pd
from conditional.schedule05 import address
from r05_adapter import PAPERS,BARS,PRICES,require
from r05_synthetic import fixture


EXPECTED='100 000 000 011 001 001 001 010 000 000 000 001 010 000 000 011 000'.split()
OPEN=(100.5,100.25,100.5,99.625,99.625,99.625,99.875,99.375,100.125,
      99.625,99.875,99.75,99.5,100.,100.5,99.625,99.875)


def cases():
    for y in range(2015,2022):
        mondays=pd.date_range(f'{y}-01-01',periods=34,freq='W-MON')
        for j,m in enumerate(mondays.date):
            yield m+timedelta(days=2),j


@lru_cache(maxsize=17)
def row(i):
    require(0<=i<17,'case ID')
    output=[]
    for k in range(1,47):
        if k<=6:
            o=OPEN[i] if k==1 else 99.75
            c=99.625 if k<=5 else 99.875
            if (i,k)==(4,6):
                c=99.75
            if (i,k)==(5,1):
                c=99.875
            h,l=101.,99.
        elif k<=10:
            o=c=99.875
            h,l=100.5,99.5
            if k==10:
                c={10:100.125,15:100.}.get(i,c)
        elif k<=12:
            o,h,l,c=100.,101.,99.,100.375 if i in (2,9,16) else 100.625
            if (i,k)==(14,12):
                c=100.5
        else:
            o=h=l=c=100.625
        output.append((o,h,l,c,1.))
    return tuple(output)


def week(d,i):
    for back in (2,1):
        for k in range(1,48):
            yield address(d-timedelta(days=back),k),99.75,100.25 if back==2 else 100.,99.5,99.75,1.
    for k,values in enumerate(row(i),1):
        yield (address(d,k),*values)
    yield address(d+timedelta(days=1),1),99.75,100.,99.5,99.75,1.


def matrix():
    seed=fixture('cash')
    records=[]
    for i,p in enumerate(PAPERS):
        records.append((p,address(date(2015,1,2),1),99.75,100.,99.5,99.75,1.))
        for d,j in cases():
            records.extend((p,*v) for v in week(d,(i+j)%17))
    fresh=pd.DataFrame(records,columns=BARS)
    factor=fresh.ticker.eq('IRAO') & fresh.vremya.ge('2015-01-20')
    fresh.loc[factor,PRICES]*=100
    fresh.loc[factor,'volume']/=100
    warm=seed.original_raw[seed.original_raw.vremya.dt.year.eq(2014)]
    raw=pd.concat([warm,fresh],ignore_index=True).sort_values(['ticker','vremya']).reset_index(drop=True)
    clock=pd.DatetimeIndex(fresh.vremya.unique(),name='begin').sort_values()
    ix=pd.Series(100.,index=clock,name='close')
    ix=pd.concat([seed.index_bars.loc[:'2014'],ix])
    return replace(seed,original_raw=raw,index_bars=ix,
                   index_days=ix.groupby(ix.index.normalize()).last().rename_axis('den'))
