"""Между двумя соседними дневными окнами."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from .krug309_311 import DIR,XG,universe,clean
from .krug375_377 import features,market,source,ENDS,warmup,K,run,regress
from .krug396_398 import center


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_outside408.py'],check=True)


def endpoints(v):
    x = clean(v)
    a = v.set_index('timestamp').loc[x.index].sort_index()
    mins = (a.index-a.index.normalize()).total_seconds()/60
    if not mins.isin(np.arange(600,1101,10)).all():
        raise ValueError('Сетка')
    day = a.index.normalize()
    f = a[a.groupby(day).open.transform('size')==51]
    out = f.iloc[::51][['open']].copy()
    out.index = out.index.normalize()
    out['morning'] = f.close.to_numpy()[5::51]
    out['end'] = f.close.to_numpy()[50::51]
    return out.reindex(day.unique())


def moves(table,t):
    d = table.index.to_series()
    valid = d.diff().dt.days.between(1,7)
    if t=='IRAO':
        valid &= ~(d.ge('2015-01-20')&d.shift().lt('2015-01-20'))
    ratio = (table.open/table.end.shift()).where(valid).dropna()
    if not ratio.between(.1,10).all():
        raise ValueError('Проверить единицы '+t)
    return pd.DataFrame(dict(g=np.log(ratio),a=np.log(table.morning/table.open),
                             b=np.log(table.end/table.morning))).dropna()


@lru_cache(None)
def panels(end):
    data = {}
    for ticker in sorted(universe(end).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        v = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
        data[ticker] = endpoints(v)
    dates = pd.concat(data,axis=1).sort_index().index
    frames = {t:moves(v.reindex(dates),t) for t,v in data.items()}
    g = pd.concat({t:v.g for t,v in frames.items()},axis=1)
    g = g.loc[g.count(axis=1)>=13]
    return {t:v.assign(m=g.drop(columns=t).median(axis=1)).dropna() for t,v in frames.items()}


def daily(p,n):
    g,a,b,m = p.g,p.a,p.b,p.m
    v = g*g+a*a+b*b
    den = v
    if n==408:
        x = [g*g,a*a,2*g*a]
    elif n==409:
        x = [2*g*b*(g<0),2*g*b*(g>0),2*a*b]
    elif n==410:
        e = g-m
        x = [m*m,e*e,2*e*(a+b)]
        den = m*m+e*e+a*a+b*b
    else:
        raise ValueError(n)
    out = pd.DataFrame(np.column_stack(x),index=p.index)
    return out.div(den.where(den>0,1.),axis=0).where(v>0,0.,axis=0)


@lru_cache(None)
def history(end,n):
    return {t:center(daily(a,n)) for t,a in panels(end).items()}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'между сессиями после full и 2019')
