from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from r05_adapter import START, END, bind
from r05_nominal import KEYS, SWITCH, recover, verify_rates
from r05_rate_fixture import candidate, make
from r05_replay import TEMP
from r05_restore import metadata118, raw1734, restore, select_raw, pq


@pytest.fixture(scope='module')
def tree():
    bind()
    TEMP.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=TEMP) as folder:
        root = Path(folder)
        spec = make(root, 'author')
        yield root, spec


def test_projection(tree, monkeypatch):
    folder, spec = tree
    original = pq.read_table
    observed = []

    def spy(stream, **kwargs):
        observed.append(kwargs)
        return original(stream, **kwargs)
    monkeypatch.setattr(pq, 'read_table', spy)
    actual = raw1734(folder/'R1734', spec['pins1734'])
    pd.testing.assert_series_equal(actual, candidate().raw_calendar, check_freq=False, check_exact=True)
    field = '__index_level_0__'
    assert observed == [dict(filters=[(field,'>=',START),(field,'<=',END)],
                             columns=['__series_value__',field])]
    assert SWITCH in recover(actual).index
    assert len(actual) == 2921


@pytest.mark.parametrize('bad', ['hole','nan','duplicate','reverse','tz','type','shift'])
def test_bad_calendar(bad):
    day = candidate().raw_calendar.copy()
    if bad == 'hole':
        day = day.drop(SWITCH)
    if bad == 'nan':
        day.loc[SWITCH] = np.nan
    if bad == 'duplicate':
        day = pd.concat([day, day.iloc[-1:]])
    if bad == 'reverse':
        day = day[::-1]
    if bad == 'tz':
        day.index = day.index.tz_localize('UTC')
    if bad == 'type':
        day = day.astype('float32')
    if bad == 'shift':
        day.index += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match='invalid RAW'):
        recover(day)


def test_late_metadata_only(monkeypatch):
    bind()
    from s5_1734_r_independent_inputs import selected_schema
    day = candidate().raw_calendar.copy()
    day.loc[END+pd.Timedelta(days=1)] = 999.
    blob = day.to_frame('__series_value__').to_parquet(index=True)
    monkeypatch.setattr(pq, 'read_table', lambda *a, **k: pytest.fail('must stop before decoder'))
    with pytest.raises(ValueError, match='upper bound'):
        select_raw(blob, selected_schema(day))


def test_absent_repeated_step():
    a, b = candidate(), candidate(True)
    pd.testing.assert_series_equal(a.raw_calendar, b.raw_calendar)
    assert len(a.rate_base_nominal)+1 == len(b.rate_base_nominal)
    with TemporaryDirectory(dir=TEMP) as temp:
        f = Path(temp)
        spec = make(f, 'independent', True)
        with pytest.raises(ValueError, match='rate_base_nominal shape'):
            restore(f/'M10', f/'R1734', f/'C118', **spec)


def test_role_and_file(tree):
    root, spec = tree
    with pytest.raises(ValueError, match='provenance'):
        metadata118(root/'C118', 'independent', spec['pins118'])
    with pytest.raises(ValueError, match='SHA mismatch'):
        raw1734(root/'R1734', dict(spec['pins1734'], manifest='0'*64))


@pytest.mark.parametrize('key', KEYS)
@pytest.mark.parametrize('change', ['sha256','dtypes','digest','index_name'])
def test_mandatory_four_checks(tree, key, change):
    root, spec = tree
    prov, view = metadata118(root/'C118', 'author', spec['pins118'])
    assert 'metrics' not in view and 'positions' not in view['artifacts']
    day = raw1734(root/'R1734', spec['pins1734'])
    pd.testing.assert_series_equal(verify_rates(day, prov, view), candidate().rate_base_nominal,
                                   check_exact=True)
    if change in ('sha256','dtypes'):
        view['artifacts']['c105_'+key][change] = '0'*64
    else:
        view['metadata']['rate_evidence_schema'][key]['sha256' if change=='digest' else change] = 'x'
    with pytest.raises(ValueError, match=key):
        verify_rates(day, prov, view)


def test_unmodified_tree(tree):
    root,spec = tree
    assert not list((root/'C118').rglob('*.parquet'))
    views, _ = restore(root/'M10', root/'R1734', root/'C118', **spec)
    assert len(views[-1]['rate_base_calendar']) == 2921
