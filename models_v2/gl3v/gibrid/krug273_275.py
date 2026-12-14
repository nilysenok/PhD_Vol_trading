"""Действующие планы собраний по двум независимым календарям."""
from functools import lru_cache
import hashlib
import json

import numpy as np
import pandas as pd

from .krug159_161 import source,warmup as load_source,run,K,ENDS
from .krug165_167 import slopes
from .krug186_188 import apply
from .g005_outputs import DATA
from .meetings_daily import ROOT,build


@lru_cache(None)
def plans():
    build(True)
    folder = ROOT.parent/'proverka'
    meta = json.loads((folder/'meetings_ACTIVE_CHECK.json').read_text())
    path = folder/'meetings_ACTIVE_INDEPENDENT.csv'
    if meta['status']!='PASS' or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
        raise ValueError('Календарь не подтверждён')
    cfg = dict(dtype={k:str for k in ('ticker','isin','ref','code','id')},parse_dates=['date','known','plan'])
    e = pd.read_csv(ROOT/'ACTIVE.csv',**cfg)
    pd.testing.assert_frame_equal(e,pd.read_csv(path,**cfg),check_exact=True)
    if not (e.known.le(e.date)&e.plan.ge(e.date)).all():
        raise ValueError('Граница раскрытия')
    return e


@lru_cache(None)
def projected(period,h):
    keys = ['ticker','date']
    ref = pd.read_parquet(DATA/f'krug_84/H84_A_{period}_h{h}.parquet',columns=keys+['Q','Q_fixed'])
    pd.testing.assert_frame_equal(source(period,h)[keys],ref[keys],check_exact=True)
    return ref[keys].assign(PF=ref.Q.where(ref.date.ge('2025-03-01'),ref.Q_fixed))


def warmup():
    plans()
    load_source()
    for period in ENDS:
        for h in (1,5,22):
            projected(period,h)


def flags(p,e,n):
    if n!=273:
        e = e[e.code.eq({274:'MEET',275:'XMET'}[n])]
    rows = pd.MultiIndex.from_frame(p[['ticker','date','PF']])
    days = e.plan.to_numpy(dtype='datetime64[D]')
    result = []
    for step in (-1,0,1):
        due = np.busday_offset(days,step,roll='forward')
        keys = pd.MultiIndex.from_frame(e[['ticker','date']].assign(PF=pd.to_datetime(due)))
        result.append(rows.isin(keys))
    return np.column_stack(result).astype(float)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = flags(projected(period,h),plans(),n)
    return regress(p,x,n)


def regress(p,x,n):
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        pred = apply(p,j)
        no = ~x.any(axis=1)
        np.testing.assert_array_equal(pred[no],p.H152_P22[no])
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],**{f'H{n}_P{k}':pred})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'планы собраний, идея после full и 2019')
