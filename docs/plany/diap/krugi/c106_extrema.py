"""Vectorized strict extrema, available after the right m-th closed bar."""
import numpy as np
import pandas as pd
from c103_inputs import normalize
from c104_patterns import compressed_update

COLUMNS = ('kind', 'center_bar', 'confirmation_bar', 'value',
           'center_time', 'confirmation_time')


def confirmed_extrema(raw, m=2):
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError('Positive integer extrema radius required')
    b = normalize(raw)
    width = 2*m+1
    if len(b) < width:
        return pd.DataFrame(columns=COLUMNS)
    windows = np.lib.stride_tricks.sliding_window_view
    prices = windows(b.close.to_numpy(), width)
    volumes = windows(b.vplus.to_numpy(), width)
    timestamps = windows(b.vremya.to_numpy(), width)
    days = windows(b.den.to_numpy(), width)
    valid = (volumes > 0).all(axis=1) & (days[:, 0] == days[:, -1])
    valid &= (np.diff(timestamps, axis=1) == np.timedelta64(10, 'm')).all(axis=1)
    other = np.concatenate((prices[:, :m], prices[:, m+1:]), axis=1)
    lows = valid & (prices[:, m] < other.min(axis=1))
    highs = valid & (prices[:, m] > other.max(axis=1))
    selected = np.flatnonzero(lows | highs)
    centers, ends = selected+m, selected+2*m
    return pd.DataFrame(dict(kind=np.where(lows[selected], 'low', 'high'),
        center_bar=centers, confirmation_bar=ends, value=b.close.to_numpy()[centers],
        center_time=b.vremya.to_numpy()[centers],
        confirmation_time=b.decision_time.to_numpy()[ends]), columns=COLUMNS)
