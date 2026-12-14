"""Перенос между дневными окнами. К509."""
from functools import lru_cache

import pandas as pd
import numpy as np
from .krug111_113 import clean,DIR,XG
from .state66 import source
from .krug159_161 import ENDS


def carry(frame):
    d = clean(frame).sort_index()
    a = frame.set_index('timestamp').loc[d.index]
    day = a.index.normalize()
    a = a.loc[a.groupby(day).open.transform('size')>=24].copy()
    a['day'] = a.index.normalize()
    g = a.groupby('day')
    def edge(position,field):
        return a[g.cumcount(ascending=position>=0)==(position if position>=0 else -position-1)].set_index('day')[field]
    close = edge(-1,'close')
    late = np.log(close/edge(-6,'open')).shift()
    gap = np.log(edge(0,'open')/close.shift())
    early = np.log(edge(5,'close')/edge(0,'open'))
    rest = np.log(close/edge(5,'close'))
    def share(x,mask):
        t = x.abs()+gap.abs()
        v = 2*np.minimum(x.abs(),gap.abs())/t.where(t>0)
        return v.where(mask&gap.abs().lt(np.log(2)),0.)
    return pd.DataFrame(dict(back=share(early,gap*early<0),
        trend=share(late,gap*late>0),second=share(rest,(gap*rest>0)&(early.abs()<gap.abs()))))


@lru_cache(None)
def history(period):
    end = pd.Timestamp(ENDS[period])
    if end>pd.Timestamp('2026-02-03'):
        raise ValueError('Граница')
    result = {}
    for ticker in sorted(source(ENDS[period]).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        bars = pd.read_parquet(path,columns=['timestamp','open','close','high','low'],
                filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
                         ('timestamp','<',end+pd.Timedelta(days=1))])
        result[ticker] = carry(bars)
    return result
