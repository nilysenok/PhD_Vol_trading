"""Ограниченная загрузка ранних срезов и контроль источников."""
import pyarrow as pa
import pyarrow.dataset as ds
import numpy as np
import pandas as pd

from early import ROOT, BOUNDS, TICKERS

SOURCE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb'
S01=SOURCE/'data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
S02=SOURCE/'moex_discovery/data/dataset_final/01_stocks/candles_10m'


def read(path,block,day,columns):
    lower,upper=map(pd.Timestamp,BOUNDS[block])
    assert pd.Timestamp('2014-01-01')<=lower<upper<=pd.Timestamp('2019-01-01')
    src=ds.dataset(path,format='parquet')
    typ=src.schema.field(day).type
    if pa.types.is_timestamp(typ):
        assert typ.tz in [None,'Europe/Moscow']
        a=lower.tz_localize(typ.tz)
        b=upper.tz_localize(typ.tz)
    elif pa.types.is_date(typ):
        a,b=lower.date(),upper.date()
    else:
        raise ValueError(f'Непроверенный тип дат {typ}')
    keep=(ds.field(day)>=pa.scalar(a,type=typ))&(ds.field(day)<pa.scalar(b,type=typ))
    if day=='date':
        keep &= ds.field('ticker').isin(TICKERS)
    p=src.to_table(columns=columns.split(),filter=keep).to_pandas()
    p[day]=pd.to_datetime(p[day]).dt.tz_localize(None)
    assert (p[day].ge(lower)&p[day].lt(upper)).all()
    key=['ticker','date'] if day=='date' else [day]
    assert not p.duplicated(key).any()
    return p.sort_values(key).reset_index(drop=True)


def values(block):
    p=read(S01,block,'date','ticker date rv jump rsv_neg')
    assert set(p.ticker)==set(TICKERS)
    assert p.date.dt.normalize().equals(p.date)
    return p


def bars(block,ticker):
    assert ticker in TICKERS
    return read(S02/f'{ticker}.parquet',block,'timestamp','timestamp open high low close volume')


def support(d,h):
    assert h in [1,5,22] and d.date.is_monotonic_increasing and d.date.is_unique
    target=d.iloc[h:]
    positive=np.isfinite(target.rv)&(target.rv>0)
    return len(d),len(target),int(positive.sum())
