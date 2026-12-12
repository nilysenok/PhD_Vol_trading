"""Фиксированные текущие запросы P58 и отдельные метки истории."""
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd
from . import puti,chtenie
from .krug45_47_core import prepare as base_prepare

ROOT=puti.REPO/'docs/plany/gibrid'
DATA=puti.REPO/'data/regen/gl3v_gibrid'
KEY=['ticker','date']
ROUNDS=(*range(36,54),55,56)


@lru_cache(None)
def members():
    out=[]
    for n in ROUNDS:
        out.extend((n,str(name)) for name in pd.read_csv(ROOT/f'krug_{n}/REZ.csv').pravilo.unique())
    if len(out)!=58 or len({name for _,name in out})!=58:raise ValueError('Изменился состав P58')
    return tuple(out)


@lru_cache(None)
def load(period,h):
    p=base_prepare(period,h).reset_index(drop=True)
    sources=[]
    for n,name in members():
        path=DATA/f'krug_{n}/{name}_{period}_h{h}.parquet'
        frame=pd.read_parquet(path,columns=KEY+[name])
        if len(frame)!=len(p):raise ValueError('Неполный экспорт P58; подмножества не выбираются')
        aligned=p[KEY].merge(frame,on=KEY,how='left',validate='one_to_one')
        values=aligned[name].to_numpy()
        if not (np.isfinite(values)&(values>0)).all():raise ValueError('Нет всех58 текущих прогнозов')
        p[name]=values
        digest=hashlib.sha256(pd.util.hash_pandas_object(aligned,index=False).to_numpy().tobytes()).hexdigest()
        sources.append(dict(period=period,h=h,member=name,source=str(path),sha256_forecast_keys=digest))
    return p,pd.DataFrame(sources)


def split(p):
    names=[name for _,name in members()]
    query=p[KEY+names].copy()
    history=p[KEY+['tp','rv']+names].copy()
    return query,history,names


def coverage(period,h):
    p,_=load(period,h)
    tags=('full','Y2026') if period=='extended' else (period,)
    raw=[]
    for tag in tags:
        frame,_=chtenie.zagruzit('harj',tag,h)
        if tag=='T2019':frame=frame.loc[frame.date.dt.year.eq(2019)]
        raw.append(frame[KEY])
    raw=pd.concat(raw,ignore_index=True)
    missing=raw.merge(p[KEY],on=KEY,how='left',indicator=True).loc[lambda t:t._merge.eq('left_only'),KEY]
    return dict(period=period,h=h,query_rows=len(p),raw_K14_rows=len(raw),excluded_export_keys=len(missing),members=58,missing_current_members=0),missing.assign(period=period,h=h)
