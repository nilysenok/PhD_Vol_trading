"""Immutable forward corporate-unit adapter for C103 only.

Every post-action quote is expressed in the old-share numeraire. The
adapter never infers factors/dates from quotes, alters timestamps/rows,
back-adjusts prefixes or modifies an underlying source file.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

FACTS = Path(__file__).with_name('c103_unit_actions.json')


def load_actions():
    return json.loads(FACTS.read_text())['actions']


def factors(ticker,timestamps,actions):
    time = pd.DatetimeIndex(pd.to_datetime(timestamps))
    price,volume,dividend = np.ones(len(time)),np.ones(len(time)),np.ones(len(time))
    for action in actions:
        if ticker!=action['ticker']:
            continue
        active = time>=pd.Timestamp(action['effective_timestamp_moscow'])
        values = [action[k] for k in ('price_divisor','volume_multiplier','dividend_divisor')]
        if not all(np.isfinite(v) and v>0 for v in values):
            raise ValueError('Corporate factors must be positive finite primary facts')
        if not values[0]==values[1]==values[2]:
            raise ValueError('Share-unit factors must preserve turnover and dividend/price')
        price[active] /= values[0]
        volume[active] *= values[1]
        dividend[active] /= values[2]
    return price,volume,dividend


def adjust_bars(raw,ticker,actions=None):
    actions = load_actions() if actions is None else actions
    b = raw.copy()
    name = 'vremya' if 'vremya' in b else 'timestamp'
    price,volume,_ = factors(ticker,b[name],actions)
    changed = price!=1
    if changed.any():
        for column in ('open','high','low','close'):
            if b[column].dtype.kind!='f':
                raise ValueError('Source OHLC must be floating point to preserve prefix bytes')
            b.loc[changed,column] = b.loc[changed,column]/np.reciprocal(price[changed])
    changed = volume!=1
    if changed.any():
        original = b.loc[changed,'volume']
        scaled = original.to_numpy()*volume[changed]
        if original.dtype.kind in 'iu':
            limits = np.iinfo(original.dtype)
            if (scaled>limits.max).any() or (scaled<limits.min).any():
                raise ValueError('Corporate volume unit overflow')
            scaled = scaled.astype(original.dtype)
        b.loc[changed,'volume'] = scaled
    return b


def adjust_dividends(dividends,actions=None):
    actions = load_actions() if actions is None else actions
    d = dividends.copy()
    for ticker,indices in d.groupby('ticker').groups.items():
        _,_,scale = factors(ticker,d.loc[indices,'last_cum'],actions)
        changed = scale!=1
        selected = np.asarray(list(indices))[changed]
        if changed.any():
            d.loc[selected,'dps'] = d.loc[selected,'dps']/np.reciprocal(scale[changed])
    return d


normalize_bars = adjust_bars
normalize_dividends = adjust_dividends
