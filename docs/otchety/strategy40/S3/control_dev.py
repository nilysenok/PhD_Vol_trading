"""Reproduce the fixed S3h control using only development-mode inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

TREND = Path(__file__).resolve().parents[5] / 'PhD_Vol_trading_gl3v_trend'
T011 = TREND / 'docs/plany/trend/t011'
sys.path.insert(0, str(T011))
import control as old
import cel_div as dv


def tape():
    """Rebuild the TRAIN fields rather than extracting the combined report archive."""
    mode = 'razrabotka'
    h = old.D3.read_hourly(mode)
    idx = old.D.read_imoex(mode)
    rates = old.D.read_rate(mode)
    mk = old.D3.build_market3(h, idx, last=old.END, rate=rates)
    file = Path(__file__).resolve().parents[4] / 'data/run/strategy40/references/s3_events.csv'
    if hashlib.sha256(file.read_bytes()).hexdigest() != '8b1c05dda855c18bd6f9ab6b8c70511797a1517bf78165e150a0bab2b0afa11d':
        raise ValueError('development reference fingerprint')
    payouts = dv.read_svod(mode, file)
    if payouts.record.max() > old.END or h.datetime.max().normalize() > old.END:
        raise ValueError('development cutoff')
    events = dv.events_by_ticker(payouts, mk.cal['D'])
    dv.check_events(mk, events)
    market = dv.with_dividends(mk, events, adjust=False)
    parts = []
    for ticker in old.T:
        b = market.bars['H1'][ticker]
        t = h.loc[h.ticker == ticker, 'datetime'].to_numpy()
        if not (len(t) == len(b.c) and np.all(t[1:] > t[:-1])):
            raise ValueError(ticker)
        parts.append(pd.DataFrame(dict(
            ticker=ticker, day=b.day, c_real=b.c, o_real=b.o,
            div_aftertax=b.div if b.div is not None else np.zeros(len(t)),
            source_bar_start_label=t,
        )))
    return pd.concat(parts, ignore_index=True)


def fixed():
    # Keep T-011's original comparison of each control row. Change only the source.
    if not __debug__ or old.END != pd.Timestamp('2021-12-30'):
        raise RuntimeError('T-011 checks must be enabled and the cutoff must be fixed')
    with patch.object(old, 'read_tape', tape):
        f = old.Fixed()
    q = f.ref
    if len(q) != 29995 or q.ticker.nunique() != 17 or q.duplicated(['date', 'ticker']).any():
        raise ValueError('unexpected S3h panel')
    if (q.date.min(), q.date.max()) != (old.START, old.END) or q.isna().any().any():
        raise ValueError('missing or out-of-range observations')
    if not np.isfinite(f.error) or f.error > 1e-12:
        raise ValueError(f.error)
    for symbol in old.T:
        if np.any(f.base[symbol][f.labels[symbol] < old.START.to_datetime64()] != 0):
            raise ValueError('warmup trade')
    return f


if __name__ == '__main__':
    f = fixed()
    print(json.dumps(dict(
        s3h_rows=len(f.ref), s4_rows=len(f.s4), max_error=f.error,
        first=str(f.ref.date.min().date()), last=str(f.ref.date.max().date()),
        tickers=len(old.T), dividends=sum(int(np.count_nonzero(b.div)) for b in f.m.bars['H1'].values()),
        source=hashlib.sha256((T011 / 'control.py').read_bytes()).hexdigest(),
    )))
