"""Ограниченная реакция на созревшие ошибки по бумагам."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,run,K
from .krug273_275 import regress
from .g005_outputs import DATA


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_score411.py'],check=True)


def levels(stream,h,feedback):
    if not stream.tp.gt(stream.date).all():
        raise ValueError('Хронология')
    frame = stream.assign(z=stream.rv/stream.H152_P22).pivot(
        index='tp',columns='ticker',values='z').sort_index()
    if frame.shape[1]!=17 or frame.count().sum()!=len(stream):
        raise ValueError('Неполный поток')
    x = frame.to_numpy()
    valid = ~np.isnan(x)
    if not (np.isfinite(x[valid]) & (x[valid]>0)).all():
        raise ValueError('Отношение')
    a = 1/np.sqrt(1+h)
    out = np.zeros_like(x,dtype=float)
    u = np.zeros(17)
    for i,z in enumerate(x):
        y = z*np.exp(-u) if feedback else z
        u = np.where(valid[i],(1-a)*u+a*((y-1)/(y+1)),u)
        out[i] = u
    return pd.DataFrame(out,index=frame.index,columns=frame.columns)


def inputs(p,tab):
    loc = tab.index.searchsorted(p.date,side='left')
    dates = np.r_[np.datetime64('NaT','ns'),tab.index.to_numpy()][loc]
    if (dates>=p.date.to_numpy()).any():
        raise ValueError('Время состояния')
    ix = tab.columns.get_indexer(p.ticker)
    if (ix<0).any():
        raise ValueError('Бумага')
    v = np.vstack([np.zeros(17),tab.to_numpy()])
    others = np.column_stack([np.median(np.delete(v,i,axis=1),axis=1) for i in range(17)])
    m = others[loc,ix]
    e = v[loc,ix]-m
    return p.assign(source_date=dates),np.column_stack([m,e,m*e])


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    stream = source(period,1) if n==413 else p
    q,x = inputs(p,levels(stream,h,n!=411))
    out = regress(q,x,n)
    if h==1 and n==413:
        for tag,v in out.items():
            f = DATA/f'krug_412/H412_{tag}_{period}_h1.parquet'
            old = pd.read_parquet(f).rename(columns={f'H412_{tag}':f'H413_{tag}'})
            pd.testing.assert_frame_equal(v,old,check_exact=True)
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'обновление уровня ошибки после full и 2019')
