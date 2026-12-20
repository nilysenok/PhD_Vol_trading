"""Artificial development-shaped input. No historical input path."""
import numpy as np
import pandas as pd

from r05_adapter import BARS, END, PAPERS, PRICES, START, Selected, bind, require


def fixture(case):
    require(case in ('positive', 'cash'), 'only the two generated cases')
    bind()
    from c118_independent_fixtures import raw
    from c110_independent_fixtures import nominal
    one = raw(case == 'cash')
    prices = pd.concat([one.assign(ticker=t)[BARS] for t in PAPERS], ignore_index=True)
    mask = (prices.ticker == 'IRAO') & (prices.vremya >= '2015-01-20')
    prices.loc[mask, PRICES] *= 100
    prices.loc[mask, 'volume'] /= 100
    dividends = pd.DataFrame(dict(ticker=['IRAO'], last_cum=[pd.Timestamp('2016-01-05')], dps=[100.]))
    # DatetimeIndex names and Series names participate in the provenance digest.
    grid = pd.DatetimeIndex(one.vremya[(one.vremya.dt.hour < 19) & (one.vremya.dt.dayofweek < 5)], name='begin')
    index = pd.Series(1000. + np.arange(len(grid)), index=grid, name='close')
    days = index.groupby(index.index.normalize()).last().rename_axis('den')
    steps = nominal().rename(None).rename_axis(None)
    rates = steps.reindex(pd.date_range(START, END), method='ffill').rename('stavka')
    return Selected(prices, dividends, days, index, steps, rates)


def check_fixture(selected, views):
    full, standard, original, sources = views
    require(len(selected.original_raw) == 10812 and len(full['setka']) == 636
            and len(standard['setka']) == 561, 'incorrect full/standard fixture')
    for ticker, frame in full['bary'].items():
        np.testing.assert_array_equal(frame[PRICES + ['volume']],
                                      full['bary']['AFLT'][PRICES + ['volume']])
    b = full['bary']['IRAO']
    day = pd.Timestamp('2016-01-05')
    require(np.array_equal(b.zapret_div, b.den == day), 'incorrect distribution ban')
    require(b.loc[b['div'] != 0, 'vremya'].tolist() == [pd.Timestamp('2016-01-06 10:00')]
            and b['div'].sum() == .01, 'DPS accounting')
    require(sources['normalized_dividends'].dps.iat[0] == 1., 'IRAO units')
    base = sources['rate_base_calendar']
    adjusted = sources['rate_adjusted_calendar']
    expected = base.copy()
    expected.loc['2014-04-25':'2014-04-27'] = .07
    expected.loc['2014-07-25':'2014-07-27'] = .075
    expected.loc['2014-12-11'] = .095
    require(adjusted.equals(expected) and int((adjusted != base).sum()) == 7, 'rate fix')
    for market, rates in [(full, adjusted), (standard, adjusted), (original, base)]:
        require(market['stavka'].equals(rates.loc[market['dni'][0]:]), 'market rate mismatch')
