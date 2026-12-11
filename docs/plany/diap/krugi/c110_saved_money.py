"""Saved complete6+9 P metrics and bar/day reconciliation, no strategy."""
import numpy as np
import pandas as pd
from c104_saved_money import verify_view, helpers, WINDOW, close_number
from c110_saved_papers import finance

P9 = ('sharpe_ew_252', 'sharpe_den', 'skos', 'kurtosis', 'n_dnej', 'let',
      'vhodov', 'dnej_v_pozicii', 'bumag_s_vhodami')


def verify_money(tables, metrics, strategy, targets):
    if not metrics or not set(P9).issubset(metrics):
        raise ValueError('Production monetary schema must contain all6+9P metrics')
    if not verify_view(tables, metrics, strategy, targets):
        raise ValueError('Production cannot skip saved monetary verification')
    p, _ = helpers()
    saved_rate = tables['rate']
    rate = pd.Series(saved_rate.rate.to_numpy(float), index=pd.DatetimeIndex(saved_rate.date))
    positions = tables['positions']
    tickers = sorted(positions.ticker.unique())
    if len(tickers) != 17:
        raise ValueError('All17 monetary paper positions are mandatory')
    expected = p.pokazateli(tables['dni'], rate, WINDOW, tickers)
    for key in P9:
        close_number(metrics[key], expected[key], 'additional P '+key)
    groups = tables['dni'].groupby('ticker', sort=False).indices
    implementation = finance()
    for ticker, raw in positions.groupby('ticker', sort=False):
        raw = raw.reset_index(drop=True)
        if raw.bar.tolist() != list(range(len(raw))):
            raise ValueError('Saved bar book index incomplete')
        expected_day = implementation.v_dni(raw, raw.position.to_numpy(float))
        saved = tables['dni'].iloc[groups[ticker]].reset_index(drop=True)
        for key in ('den', 'net', 'eksp', 'vhody', 'oborot', 'komissiya'):
            if key == 'den':
                if pd.to_datetime(saved.den).tolist() != pd.to_datetime(expected_day.den).tolist():
                    raise ValueError('Saved financial dates differ from full bar ledger')
            elif not np.array_equal(saved[key].to_numpy(float), expected_day[key].to_numpy(float), equal_nan=True):
                raise ValueError('Saved financial bar/day mismatch: '+key)
    return True
