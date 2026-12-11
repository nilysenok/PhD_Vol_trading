"""Explicit canonical I/P/ST boundary and pure synthetic market completion."""
import numpy as np
import pandas as pd
from c103_inputs import normalize
from c104_book import assemble, score_result


def prepare_market_boundary(market):
    bars = market['bary']
    complete = ('dni' in market and 'setka' in market and
                all('i_setki' in raw and 'i_dnya' in raw and 'den' in raw for raw in bars.values()))
    if complete:
        return market
    prepared = {ticker: normalize(raw) for ticker, raw in sorted(bars.items())}
    grid = pd.DatetimeIndex(np.unique(np.concatenate([raw.vremya.to_numpy() for raw in prepared.values()])))
    calendar = pd.DatetimeIndex(np.unique(np.concatenate([raw.den.to_numpy() for raw in prepared.values()])))
    for raw in prepared.values():
        raw['i_setki'] = grid.searchsorted(raw.vremya).astype(np.int64)
        raw['i_dnya'] = calendar.searchsorted(raw.den).astype(np.int64)
    return dict(market, bary=prepared, setka=grid, dni=calendar,
                bumagi=market.get('bumagi', sorted(prepared)))
