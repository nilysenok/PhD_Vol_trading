from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from r05_adapter import (assemble, check_selected, compare_input_proofs, fingerprints,
                         match_both_roles, validate_view)
from r05_synthetic import fixture, check_fixture


@pytest.fixture(scope='module')
def base():
    selected = fixture('positive')
    views = assemble(selected)
    return selected, views


def test_qualification(base):
    selected, views = base
    check_fixture(selected, views)
    expected = fingerprints(views)
    compare_input_proofs(expected, dict(expected, round='C118'))
    for field in expected:
        with pytest.raises(ValueError, match=field):
            compare_input_proofs(expected, dict(expected, **{field: None}))
    with pytest.raises(ValueError, match='C118 provenance pin'):
        match_both_roles(views, dict(author=b'{}', independent=b'{}'))
    with pytest.raises(ValueError, match='both C118 roles'):
        match_both_roles(views, dict(author=b'{}'))


@pytest.mark.parametrize('bad', ['outside', 'overlap', 'duplicate', 'unsorted', 'invalid_high',
                                 'volume', 'ticker', 'missing', 'time_zone', 'nan'])
def test_price_rejections(base, bad):
    selected, _ = base
    raw = selected.original_raw.copy()
    if bad == 'outside':
        raw.loc[raw.index[-1], 'vremya'] = pd.Timestamp('2021-12-31')
    if bad in ('overlap', 'duplicate', 'unsorted'):
        raw.loc[1, 'vremya'] = raw.loc[0, 'vremya'] + pd.Timedelta(
            minutes={'overlap': 9, 'duplicate': 0, 'unsorted': -1}[bad])
    if bad == 'invalid_high':
        raw.loc[0, 'high'] = 1.
    if bad == 'volume':
        raw.loc[0, 'volume'] = -1.
    if bad == 'ticker':
        raw.loc[0, 'ticker'] = 'FAKE'
    if bad == 'missing':
        raw = raw[raw.vremya.dt.year != 2014]
    if bad == 'time_zone':
        raw['vremya'] = raw.vremya.dt.tz_localize('UTC')
    if bad == 'nan':
        raw.loc[0, 'low'] = np.nan
    with pytest.raises(ValueError):
        check_selected(replace(selected, original_raw=raw))


@pytest.mark.parametrize('key', ['index_days', 'index_bars', 'raw_calendar',
                                 'rate_base_nominal', 'original_dividends'])
def test_auxiliary_rejections(base, key):
    selected, _ = base
    value = getattr(selected, key).copy()
    if key == 'original_dividends':
        value.loc[0, 'last_cum'] = pd.Timestamp('2021-12-31')
    else:
        value = value.iloc[1:]
        if key == 'index_bars':
            value.iloc[-1] += 1
    with pytest.raises(ValueError):
        check_selected(replace(selected, **{key: value}))


def test_calendar_integrity(base):
    _, views = base
    view = deepcopy(views[0])
    view['bary']['IRAO'].loc[0, 'i_setki'] = 1
    with pytest.raises(ValueError, match='address'):
        validate_view(view, 'full')
    with pytest.raises(ValueError, match='calendar'):
        validate_view(dict(views[0], dni=views[0]['dni'][1:]), 'full')
