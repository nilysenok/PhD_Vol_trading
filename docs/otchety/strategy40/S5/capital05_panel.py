"""Synthetic full coverage only. No historical calendar or assumed historical publication times."""
from dataclasses import replace
from fractions import Fraction as Q

import numpy as np
import pandas as pd

from peer05_engine import DAY_BOOKS, create_signals
from r05_adapter import BARS, PAPERS, PRICES, STEP, TRADE, require
from r05_synthetic import fixture


def panel():
    selected = fixture('positive')
    one = selected.original_raw.query('ticker == "AFLT"')
    dates = pd.DatetimeIndex(one.vremya.dt.normalize().unique())
    active = set(one.loc[one.close == 130., 'vremya'].dt.normalize())
    require(len(dates) == 53 and len(active) == 7, 'template changed')
    stamps = pd.DatetimeIndex([d + pd.Timedelta(minutes=590 + 10*k)
                               for d in dates for k in range(1, 56)])
    parts = []
    for i, paper in enumerate(PAPERS):
        price = np.full((53, 55), 100.)
        opened = price.copy()
        volume = np.full_like(price, 20.)
        volume[:, :4] = 1000.
        for j, d in enumerate(dates):
            if d not in active:
                continue
            t = 4 if i < 9 else 5
            seq = 17*(d.year-2015)+i
            c, o = price[j], opened[j]
            c[0] = 98. if i % 3 else 100.
            c[t-1:6] = 104.
            c[6:9] = [130., 90., 140.]
            c[9:] = 135.
            c[46:] = 150.
            o[:] = c
            o[t] = 100. if i % 2 else 104.
            o[t+1] = 103.
            o[12] = (105. if i % 4 else 97.) + seq/100.
            o[50] = 150. + seq/100.
            volume[j, 6:10] = [3000., 1000., 6000., 6000.]
            volume[j, 46] = 6000.
        o, c = opened.ravel(), price.ravel()
        raw = pd.DataFrame(dict(ticker=paper, vremya=stamps, open=o, high=np.maximum(o,c)+1.,
                                low=np.minimum(o,c)-1., close=c, volume=volume.ravel()))
        if paper == 'IRAO':
            mask = raw.vremya >= '2015-01-20'
            raw.loc[mask, PRICES] *= 100
            raw.loc[mask, 'volume'] /= 100
        parts.append(raw[BARS])
    return replace(selected, original_raw=pd.concat(parts, ignore_index=True))


def frame(market):
    times = pd.DatetimeIndex(market['setka'])
    dates = list(times.normalize().unique())
    desired = pd.DatetimeIndex([d + pd.Timedelta(minutes=590 + 10*k)
                                for d in dates for k in range(1, 56)])
    require(len(dates) == 53 and times.equals(desired)
            and all(times.equals(pd.DatetimeIndex(b.vremya)) for b in market['bary'].values()),
            'only the artificial complete 53 by 55 grid')
    return dates


def matrix_signals(market):
    dates = frame(market)
    cubes = [np.stack([market['bary'][p][col].to_numpy().reshape(53, 55)
                       for p in PAPERS]) for col in ('high', 'low', 'close')]
    h, l, c = cubes
    records = []
    for j, date in enumerate(dates):
        if date < TRADE:
            continue
        prev = c[:, j-1, -1]
        lower = l[:, j-1].min(axis=1)
        pivot3 = h[:, j-1].max(axis=1) + lower + prev
        # Closes, extrema for P and the first ten observations are integers here.
        require(np.equal(c[:, j, :10] % 1, 0).all() and (prev == prev[0]).all(), 'integer basket')
        for i, paper in enumerate(PAPERS):
            close = c[i, j]
            picks = {}
            bound = h[i, j, :3].max()
            hit = np.flatnonzero(close[3:10] > bound)
            if len(hit):
                k = hit[0]+3
                picks['AI'] = picks['CM'] = k+2
                if k < 9:
                    picks['AD'] = k+3
                    if l[i, j, k+1] > bound:
                        picks['A'] = k+3
                other = c[:, j, :k+1].sum(axis=0) - close[:k+1]
                upper = other[:3].max()
                if other[-1] > upper:
                    picks['CQ'] = k+2
                    if np.any(other[3:-1] > upper):
                        picks['C'] = k+2
            rebound = np.flatnonzero((3*close[2:9] <= pivot3[i]) & (3*close[3:10] > pivot3[i]))
            if len(rebound):
                k = rebound[0]+3
                picks['BP'] = k+2
                if close[:k].min() < lower[i]:
                    picks['B'] = k+2
            records.extend((date, paper, book, picks.get(book, 0)) for book in DAY_BOOKS)
    return pd.DataFrame(records, columns=['date', 'ticker', 'book', 'entry_slot'])


def individual_signals(market):
    dates = frame(market)
    sessions = [d for d in dates if d >= TRADE]
    calendar = {(d, k): d + pd.Timedelta(minutes=590+10*k)
                for d in sessions for k in range(1, 56)}
    bars, previous = {}, {}
    for paper, source in market['bary'].items():
        prior = None
        for d, group in source.groupby('den'):
            if d in sessions:
                high, low, close = map(lambda x: Q(str(x)), (prior.high.max(), prior.low.min(),
                                                            prior.close.iloc[-1]))
                previous[d, paper] = ((high+low+close)/3, low, close)
                for k, row in enumerate(group.head(10).itertuples(), 1):
                    bars[d, paper, k] = dict(high=Q(str(row.high)), low=Q(str(row.low)),
                                             close=Q(str(row.close)), available=row.vremya+STEP)
            prior = group
    events, signals = create_signals(dict(trade_dates=sessions), calendar, bars, previous, PAPERS)
    mapping = {(r['date'], r['paper'], r['book']): r['entry_slot'] for r in signals}
    require(len(events) == 28*17*8 and len(mapping) == len(signals), 'decision count')
    return pd.DataFrame([(d, p, k, mapping.get((d,p,k), 0)) for d in sessions for p in PAPERS
                         for k in DAY_BOOKS], columns=['date', 'ticker', 'book', 'entry_slot'])
