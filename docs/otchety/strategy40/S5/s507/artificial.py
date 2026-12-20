"""Generate TRIAL07. No stored market input. The first 20 weekdays of every even month."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
from r05_adapter import PAPERS,BARS,END,PRICES,require
from r05_synthetic import fixture
from s507.examples import assignment,dates,template,stamp


def cases():
    for y in range(2015,2022):
        for m in range(1,12,2):
            for i,d in enumerate(dates(y,m)):
                yield d,i


def series(i,axis,years=range(2015,2022),months=range(1,12,2)):
    raw=np.full((len(axis),5),97.,float)
    raw[:,4]=1.
    for y in years:
        for m in months:
            n=assignment(y,m,i)
            edits=template(n,y,m)
            for k,v in edits.items():
                raw[axis.get_loc(stamp(*k))]=v
    return raw


def matrix():
    seed=fixture('cash')
    days=pd.bdate_range('2014-12-01',END)
    included=[]
    for d in days:
        if d.month%2 or d.day<=28:
            included.append(d)
    require(sum(d.month==12 and d.year==2014 for d in included)==20,'warmup')
    stamps=np.array(included,dtype='datetime64[ns]')[:,None]+np.arange(600,1070,10)*np.timedelta64(1,'m')
    axis=pd.DatetimeIndex(stamps.flatten(),name='begin')
    pieces=[]
    for i,p in enumerate(PAPERS):
        part=pd.DataFrame(series(i,axis),columns=[*PRICES,'volume'])
        part['ticker']=p
        part['vremya']=axis
        if p=='IRAO':
            select=part.vremya.ge('2015-01-20')
            part.loc[select,PRICES]*=100
            part.loc[select,'volume']/=100
        pieces.append(part[BARS])
    earlier=seed.original_raw[seed.original_raw.vremya<axis[0]]
    raw=pd.concat([earlier,*pieces],ignore_index=True).sort_values(['ticker','vremya']).reset_index(drop=True)
    index=seed.index_bars
    ix=pd.concat([index[index.index<axis[0]],pd.Series(100.,index=axis,name='close')])
    return replace(seed,original_raw=raw,index_bars=ix,
                   original_dividends=seed.original_dividends.iloc[:0].copy(),
                   index_days=ix.groupby(ix.index.normalize()).last().rename_axis('den'))
