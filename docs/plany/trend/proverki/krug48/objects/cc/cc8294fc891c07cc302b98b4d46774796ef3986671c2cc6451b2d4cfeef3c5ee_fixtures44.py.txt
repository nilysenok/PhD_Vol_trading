"""Synthetic objects only, not a loader or production strategy helper."""
from types import SimpleNamespace
import numpy as np


def bars(close, dates=None):
    c=np.asarray(close,float)
    days=(np.datetime64('2017-01-01')+np.arange(len(c)).astype('timedelta64[D]')
          if dates is None else np.asarray(dates,dtype='datetime64[D]'))
    return SimpleNamespace(c=c,o=c.copy(),h=c*1.01,l=c*.99,
                           day=days.copy(),days=days.copy())


def market(daily, intraday=None):
    return SimpleNamespace(bars={'D':daily,'H4':intraday or daily})
