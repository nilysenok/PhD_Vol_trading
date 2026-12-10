"""Immutable C105 nominal-rate adapter, before calendar/per-day conversion.

No rate or market files are opened here. Optional load_actions reads only
the preregistered action/fact documents and their proof hashes.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent
VIEW = 'C105_CBR_EFFECTIVE_2014_V1'
BASE_VERSION = 'CBR_DECISION_DATES_V1'
AUDIT_SHA = '188004d51c7e42a9e54adf57a92b72cee25620f03327cab964180e079bcd449b'
CORRECTIONS = (('2014-04-25', '2014-04-27', 7.5, 7., '2014-04-28'),
               ('2014-07-25', '2014-07-27', 8., 7.5, '2014-07-28'),
               ('2014-12-11', '2014-12-11', 10.5, 9.5, '2014-12-12'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_actions(actions):
    expected = [tuple(row[k] for k in ('from', 'through', 'expected_original_pct',
        'corrected_pct', 'new_rate_effective_date')) for row in actions.get('corrections', [])]
    if (actions.get('schema') != 1 or actions.get('view') != VIEW
            or actions.get('series') != 'osnovnoj' or actions.get('raw_source_is_immutable') is not True
            or expected != list(CORRECTIONS) or actions.get('unchanged_after') != '2014-12-11'
            or actions.get('audit_csv_sha256') != AUDIT_SHA
            or actions.get('audit_csv') != 'docs/plany/diap/krugi/key_rate_2014_2017_primary.csv'):
        raise ValueError('Unknown C105 rate action schema/version/content')
    return copy.deepcopy(actions)


def load_actions(path=None):
    path = BASE/'c105_rate_actions.json' if path is None else Path(path)
    actions = validate_actions(json.loads(path.read_text()))
    if sha(ROOT/actions['audit_csv']) != actions['audit_csv_sha256']:
        raise ValueError('Primary-rate audit CSV changed')
    return actions


def asof_values(series, dates):
    dates = pd.DatetimeIndex(dates)
    previous = series.index.searchsorted(dates, side='right')-1
    if (previous < 0).any():
        raise ValueError('Nominal rate source does not cover correction/boundary')
    return series.to_numpy()[previous]


def adjust_nominal(series, actions=None, units='annual_fraction', source_version=BASE_VERSION):
    actions = load_actions() if actions is None else validate_actions(actions)
    if units != 'annual_fraction' or source_version != BASE_VERSION:
        raise ValueError('Unknown nominal source units/version')
    if (series.attrs.get('nominal_units', units) != units
            or series.attrs.get('base_version', source_version) != source_version):
        raise ValueError('Contradictory nominal source units/version metadata')
    if series.attrs.get('c105_rate_view') is not None:
        raise ValueError('Nominal rate view already adjusted or unknown')
    if (not isinstance(series.index, pd.DatetimeIndex) or series.index.tz is not None
            or not series.index.equals(series.index.normalize()) or not series.index.is_unique
            or not series.index.is_monotonic_increasing or series.dtype != np.dtype('float64')
            or not np.isfinite(series.to_numpy()).all()):
        raise ValueError('Expected finite sorted unique float64 nominal annual rates by date')
    insertion = {}
    for start, end, old, corrected, effective in CORRECTIONS:
        days = pd.date_range(start, end)
        expected = old/100.
        if not (asof_values(series, days) == expected).all():
            raise ValueError('Unexpected original nominal rate: '+start)
        if asof_values(series, [pd.Timestamp(start)-pd.Timedelta(days=1)])[0] != corrected/100.:
            raise ValueError('Unexpected pre-decision nominal boundary: '+start)
        if asof_values(series, [effective])[0] != expected:
            raise ValueError('Unexpected effective-date nominal boundary: '+effective)
        insertion[pd.Timestamp(start)] = corrected/100.
        insertion[pd.Timestamp(effective)] = expected
    out = series.copy(deep=True)
    for start, end, old, corrected, effective in CORRECTIONS:
        out.loc[(out.index >= start)&(out.index <= end)] = corrected/100.
    for date, value in insertion.items():
        out.loc[date] = value
    out = out.sort_index()
    out.index.name, out.name = series.index.name, series.name
    out.attrs = dict(series.attrs, c105_rate_view=VIEW, nominal_units=units,
                     base_version=source_version)
    future = series.index >= pd.Timestamp('2015-01-01')
    if not np.array_equal(series.loc[future].to_numpy().view('u8'),
                          out.loc[out.index >= pd.Timestamp('2015-01-01')].to_numpy().view('u8')):
        raise ValueError('Post2014 nominal input rates changed')
    return out


def proof(actions=None):
    actions = load_actions() if actions is None else validate_actions(actions)
    return dict(view_id=VIEW, units='annual_fraction', source_version=BASE_VERSION,
        action_sha256=sha(BASE/'c105_rate_actions.json'), audit_csv_sha256=actions['audit_csv_sha256'],
        audit_csv=actions['audit_csv'],
        addendum_sha256=sha(ROOT/'docs/plany/diap/kartochki/C105_RATE_VIEW.md'),
        transformation='nominal annual steps -> unchanged calendar converter -> unchanged book')
