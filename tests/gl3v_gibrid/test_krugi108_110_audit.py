"""Synthetic independent tests: no real observations or disclosed metrics."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec = importlib.util.spec_from_file_location('audit108', Path(__file__).resolve().parents[2] / 'docs/plany/gibrid/proverka/krugi108_110.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def bars(day, count=10):
    start = pd.Timestamp(day) + pd.Timedelta(hours=10)
    begin = pd.date_range(start, periods=count, freq='10min')
    return pd.DataFrame({'begin': begin, 'end': begin + pd.Timedelta(minutes=10), 'close': np.arange(count) + 10.})


def test_cutoff_and_future_mutation():
    today = bars('2020-01-02')
    excluded = pd.DataFrame({'begin': [pd.Timestamp('2020-01-02 18:20'), pd.Timestamp('2020-01-02 09:50')],
        'end': [pd.Timestamp('2020-01-02 18:30'), pd.Timestamp('2020-01-02 10:00')], 'close': [999., 999.]})
    raw = pd.concat([today, excluded, bars('2020-01-03')], ignore_index=True)
    expected = a.daily_statistics(raw)
    raw.loc[raw.end.ge(pd.Timestamp('2020-01-02 18:30')), 'close'] *= 10
    pd.testing.assert_series_equal(expected.loc[pd.Timestamp('2020-01-02')], a.daily_statistics(raw).loc[pd.Timestamp('2020-01-02')])
    assert expected.loc[pd.Timestamp('2020-01-02'), 'r'] == 19
    assert expected.loc[pd.Timestamp('2020-01-02'), 'e'] == 12
    assert expected.loc[pd.Timestamp('2020-01-02'), 'v'] == 14.5


def test_ten_bars_and_invalid_values():
    assert a.daily_statistics(bars('2020-01-02', 9)).empty
    b = bars('2020-01-02')
    with pytest.raises(AssertionError):a.daily_statistics(pd.concat([b, b.iloc[:1]]))
    b.loc[0, 'close'] = -1
    with pytest.raises(AssertionError):a.daily_statistics(b)
    b = bars('2020-01-02');b.loc[0, 'end'] = b.loc[0, 'begin'] - pd.Timedelta(seconds=1)
    with pytest.raises(AssertionError):a.daily_statistics(b)


def test_formulas_missing_stale_and_no_future():
    dates = pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-11'])
    daily = pd.DataFrame({'r': [2., 8., 18., 50.], 'e': [1., 2., 3., 5.], 'v': [2., 4., 3., 5.]}, index=dates)
    query = pd.to_datetime(['2020-01-01', '2020-01-03', '2020-01-04', '2020-01-11'])
    np.testing.assert_allclose(a.multipliers(query, daily, 108, 2), [1., np.sqrt(18/5), 1., 1.])
    np.testing.assert_allclose(a.multipliers(query, daily, 109, 2), [1., 6/3, 1., 1.])
    np.testing.assert_allclose(a.multipliers(query, daily, 110, 2), [1., 1.5/6, 1., 1.])
    altered = daily.copy();altered.loc[pd.Timestamp('2020-01-11'), 'r'] *= 100
    np.testing.assert_array_equal(a.multipliers(query[:3], daily, 108, 2), a.multipliers(query[:3], altered, 108, 2))
