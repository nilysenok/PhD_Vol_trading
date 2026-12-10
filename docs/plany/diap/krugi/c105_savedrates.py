"""Saved-only nominal/calendar-rate proof; never opens external rate CSVs."""
import json
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical
from c104_provenance import selected_digest
from c105_rates import VIEW, BASE_VERSION, AUDIT_SHA, validate_actions, adjust_nominal, asof_values

KEYS = ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')


def archived_actions(root, provenance, source_snapshots):
    paths = dict(provenance['contract_sha256'])
    wanted = ('docs/plany/diap/kartochki/C105_RATE_VIEW.md',
              'docs/plany/diap/krugi/c105_rate_actions.json',
              'docs/plany/diap/krugi/key_rate_2014_2017_primary.csv')
    if not set(wanted).issubset(paths):
        raise ValueError('Rate action/addendum/primary-audit contract snapshots missing')
    proof = provenance.get('rate_view', {})
    if (proof.get('view_id') != VIEW or proof.get('source_version') != BASE_VERSION
            or proof.get('units') != 'annual_fraction'
            or paths[wanted[2]] != AUDIT_SHA or proof.get('audit_csv_sha256') != AUDIT_SHA
            or proof.get('action_sha256') != paths[wanted[1]]
            or proof.get('addendum_sha256') != paths[wanted[0]]):
        raise ValueError('Rate view/facts/source version proof mismatch')
    action_path = within(root, source_snapshots[wanted[1]]['path'])
    return validate_actions(json.loads(action_path.read_text()))


def series_from_table(root, view, key):
    schema = view['metadata']['rate_evidence_schema'][key]
    frame = pd.read_parquet(within(root, view['artifacts']['c105_'+key]['path']))
    series = pd.Series(frame.nominal_rate.to_numpy(),
        index=pd.DatetimeIndex(frame.date).rename(schema['index_name']), name=schema['name'])
    if str(series.dtype) != schema['dtype'] or selected_digest(series) != schema['sha256']:
        raise ValueError('Saved selected-rate schema/index/value hash mismatch')
    return series


def verify_rate_view(root, view, expected_view, provenance, actions):
    metadata = view.get('metadata', {})
    if metadata.get('rate_view_id') != expected_view or set(metadata.get('rate_evidence_schema', {})) != set(KEYS):
        raise ValueError('Missing/wrong rate view or base/adjusted evidence inventory')
    expected_proof = {key: value for key, value in provenance['rate_view'].items() if key != 'selected_hashes'}
    if canonical(metadata.get('rate_view_proof')) != canonical(expected_proof):
        raise ValueError('Manifest rate facts proof differs from selected provenance')
    series = {key: series_from_table(root, view, key) for key in KEYS}
    for key in KEYS:
        digest = selected_digest(series[key])
        if (digest != provenance['rate_view']['selected_hashes'][key]
                or digest != provenance['selected_sources'][key]):
            raise ValueError('Saved rate evidence differs from selected input provenance')
    expected = adjust_nominal(series['rate_base_nominal'], actions)
    adjusted = series['rate_adjusted_nominal']
    if not expected.index.equals(adjusted.index) or not np.array_equal(
            expected.to_numpy().view('u8'), adjusted.to_numpy().view('u8')):
        raise ValueError('Saved nominal rate action replay differs')
    for kind in ('base', 'adjusted'):
        nominal, calendar = series['rate_'+kind+'_nominal'], series['rate_'+kind+'_calendar']
        if not calendar.index.equals(pd.date_range(calendar.index[0], calendar.index[-1], freq='D')):
            raise ValueError('Saved nominal calendar is incomplete')
        if not np.array_equal(asof_values(nominal, calendar.index).view('u8'), calendar.to_numpy().view('u8')):
            raise ValueError('Calendar conversion differs from nominal past-only forward fill')
    rate = pd.read_parquet(within(root, view['artifacts']['rate']['path']))
    chosen = series['rate_base_calendar' if expected_view == BASE_VERSION else 'rate_adjusted_calendar']
    actual = chosen.reindex(pd.DatetimeIndex(rate.date)).to_numpy()
    if not np.array_equal(actual.view('u8'), rate.rate.to_numpy().view('u8')):
        raise ValueError('Actual financial rate differs from declared selected view')
