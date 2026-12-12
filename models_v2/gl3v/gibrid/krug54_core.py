"""К57: только агрегируемые потери нижней границы, не прогнозы."""
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd
from . import chtenie,metr,puti
from .krug36_core import load,KEY
from .krug37 import inputs

DATA=puti.REPO/'data/regen/gl3v_gibrid'


@lru_cache(None)
def vertices(period,h):
    p,_=load(period,h)
    lg,_=chtenie.zagruzit('lgbm',period,h,bez_signala=True)
    if period=='T2019':
        p=p.loc[p.date.dt.year.eq(2019)]
        lg=lg.loc[lg.date.dt.year.eq(2019)]
    p=p[['ticker','date','f','f_harj']].rename(columns={'f':f'K11_h{h}','f_harj':f'K14_h{h}'})
    return p.merge(lg[['ticker','date','f']].rename(columns={'f':f'LG_h{h}'}),on=['ticker','date'],how='outer',validate='one_to_one')


def maximum_addition(p,period,h):
    values=[];manifest=[]
    for n in range(39,45):
        paths=sorted((DATA/f'krug_{n}').glob(f'H{n}_*_{period}_h{h}.parquet'))
        if len(paths)!=3:raise ValueError('Ожидались три опубликованные добавки')
        for path in paths:
            name=path.name.removesuffix(f'_{period}_h{h}.parquet')
            column='add_'+name.split('_',1)[1]
            source=pd.read_parquet(path,columns=KEY+[column])
            pd.testing.assert_frame_equal(p[KEY],source[KEY],check_dtype=False)
            if source[column].isna().any() or source[column].lt(0).any():raise ValueError('Некорректная добавка')
            values.append(source[column].to_numpy())
            digest=hashlib.sha256(pd.util.hash_pandas_object(source,index=False).to_numpy().tobytes()).hexdigest()
            manifest.append(dict(path=str(path),columns=','.join(KEY+[column]),sha256_normalized=digest))
    return np.max(values,axis=0),manifest


def minimum_loss(rv,low,high):
    if not ((low>0)&(high>=low)).all():raise ValueError('Некорректный интервал')
    # No minimizing forecast vector is constructed or exported.
    result=np.where(rv<low,metr.qlike(low,rv),np.where(rv>high,metr.qlike(high,rv),0.))
    if result.min() < -1e-12:raise ValueError('Отрицательная QLIKE ниже погрешности')
    return np.maximum(result,0.)


def calculate(period,h):
    p=inputs(period,h).reset_index(drop=True)
    own=p[['f','f_harj','B']].to_numpy()
    low=own.min(axis=1);high=own.max(axis=1)
    addition,manifest=maximum_addition(p,period,h)
    extended=[]
    for short in (hh for hh in (1,5,22) if hh<=h):
        v=p[['ticker','date']].merge(vertices(period,short),on=['ticker','date'],how='left',validate='one_to_one')
        cols=[c for c in v if c not in ('ticker','date')]
        if v[cols].isna().any().any():raise ValueError('Нет сырого короткого прогноза; нижняя граница не считается')
        extended.append(v[cols].to_numpy())
    pool=np.column_stack(extended)
    intervals=((low,high),(low,high+addition),(pool.min(axis=1),pool.max(axis=1)+addition))
    losses=[];coverage=[]
    for j,(lo,hi) in enumerate(intervals,1):
        bound=minimum_loss(p.rv.to_numpy(),lo,hi)
        losses.append(bound)
        coverage.append(dict(period=period,h=h,klass=f'LB54_C{j}',n=len(p),below=int((p.rv.to_numpy()<lo).sum()),inside=int(((p.rv.to_numpy()>=lo)&(p.rv.to_numpy()<=hi)).sum()),above=int((p.rv.to_numpy()>hi).sum()),with_dividend=int((addition>0).sum())))
    if (losses[1]>losses[0]+1e-12).any() or (losses[2]>losses[1]+1e-12).any():raise AssertionError('Нарушена вложенность нижних потерь')
    if not ((intervals[2][0]<=low+1e-15)&(intervals[2][1]>=high+addition-1e-15)).all():raise AssertionError('Нарушена вложенность интервалов')
    return p[KEY],losses,coverage,manifest


def m17_loss(keys,loss):
    return float(pd.Series(loss,index=keys.index).groupby(keys.ticker).mean().mean())
