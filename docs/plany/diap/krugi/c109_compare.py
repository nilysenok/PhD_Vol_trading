"""Read-only C109 role-output comparison. Full semantic audits are separate."""
import json
import numbers
from pathlib import Path
import numpy as np
import pandas as pd
from c104_artifacts import verify, within, canonical
from c109_spec import NAMES
from c109_ids import scientific


def selected_root(path):
    root = Path(path)
    verify(root)
    result = json.loads((root/'result.json').read_text())
    if result.get('selected') == 'selected':
        root = root/'selected'
        verify(root)
    return root


def manifests(root):
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    result = {}
    for event in events:
        if event['status'] != 'SUCCESS':
            continue
        if event['name'] in result:
            raise ValueError('Duplicate success name in comparison input')
        result[event['name']] = json.loads(within(root, event['manifest']).read_text())
    if set(result) != {'control_S5', 'control_S6', *NAMES}:
        raise ValueError('Comparison requires both complete eight-callback outputs')
    return result


def numbers_equal(left, right, path='metrics'):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise ValueError('Compared scalar inventory differs: '+path)
        return max((numbers_equal(left[k], right[k], path+'.'+str(k)) for k in left), default=0.)
    if isinstance(left, numbers.Number) and isinstance(right, numbers.Number):
        if not np.isclose(left, right, rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError('Compared monetary scalar differs: '+path)
        return 0. if not np.isfinite([left, right]).all() else abs(float(left)-float(right))
    if left != right:
        raise ValueError('Compared nonnumeric scalar differs: '+path)
    return 0.


def table(root, view, name):
    if name not in view['artifacts']:
        raise ValueError('Missing compared saved table: '+name)
    return pd.read_parquet(within(root, view['artifacts'][name]['path']))


def frames_equal(left, right, keys, columns=None, *, tolerance=1e-12):
    columns = list(left.columns) if columns is None else list(columns)
    if not set(columns).issubset(right) or not set(keys).issubset(left) or not set(keys).issubset(right):
        raise ValueError('Compared saved table schema incomplete')
    a = left.sort_values(keys, kind='stable')[columns].reset_index(drop=True)
    b = right.sort_values(keys, kind='stable')[columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, rtol=0, atol=tolerance)


def models_equal(left, right):
    def reduced(frame):
        result = {}
        for row in frame.itertuples(index=False):
            key = (row.model_id, row.head)
            if key in result:
                raise ValueError('Duplicate compared scientific model/head')
            result[key] = scientific(json.loads(row.model_json))
        return [(key[0], key[1], result[key]) for key in sorted(result)]
    if canonical(reduced(left)) != canonical(reduced(right)):
        raise ValueError('Scientific model coefficients/trees/snapshot IDs differ')


def compare_primary(a_root, a, b_root, b):
    shared = dict(paper_campaigns=['sample_id', 'ticker', 'centre_id', 'signal_time', 'signal_bar',
        'ready', 'defined', 'namespace', 'status', 'label_end', 'y_exc', 'nominal', 'rf_cost',
        'ticks', 'U', 'U_ticks', 'entry_bar', 'exit_bar', 'window_start', 'window_end',
        'eligible', 'paper_eligible', 'anchor', 'lower', 'target', 'deadline_days', 'A', 'P', 'C', 'W', 'Q0',
        *[f'x{i}' for i in range(8)], *[f'b{i}' for i in range(8)]],
        opportunities=['sample_id', 'ticker', 'day', 'signal_bar', 'signal_time', 'ready', 'eligible',
            'anchor', 'lower', 'target', 'deadline_days', 'A', 'P', 'C', 'W', 'Q0', 'parameter',
            *[f'x{i}' for i in range(8)], *[f'b{i}' for i in range(8)]])
    for name, keys in (('model_fits', ['fit_cutoff', 'group']),
            ('model_selected', ['model_id', 'head', 'selected_order']),
            ('model_trace', ['model_id', 'head', 'stage', 'path']),
            ('ridge_moments', ['model_id', 'head']),
            ('model_predictions', ['clock', 'ticker', 'model_id', 'head']),
            ('paper_campaigns', ['sample_id']), ('paper_days', ['sample_id', 'den']),
            ('paper_ledger', ['sample_id', 'bar']), ('opportunities', ['ticker', 'signal_time']),
            ('campaigns', ['ticker', 'campaign']), ('decisions', ['ticker', 'bar', 'phase']),
            ('states', ['ticker', 'bar'])):
        left, right = table(a_root, a, name), table(b_root, b, name)
        if name == 'campaigns':
            columns = ['ticker', 'campaign', 'entry_bar', 'exit_bar', 'entry', 'exit', 'status',
                       'model_id', 'fit_cutoff', 'lower', 'target', 'deadline_days', 'cap']
        else:
            columns = shared.get(name, list(left.columns))
        frames_equal(left, right, keys, columns)
    models_equal(table(a_root, a, 'model_models'), table(b_root, b, 'model_models'))


def compare_saved(author, independent):
    a_root, b_root = selected_root(author), selected_root(independent)
    a_all, b_all = manifests(a_root), manifests(b_root)
    max_error, arrays, views = 0., 0, 0
    for name, a_manifest in a_all.items():
        b_manifest = b_all[name]
        if set(a_manifest['views']) != set(b_manifest['views']):
            raise ValueError('Four-control/primary view inventories differ')
        for view_name, a in a_manifest['views'].items():
            b = b_manifest['views'][view_name]
            max_error = max(max_error, numbers_equal(a['metrics'], b['metrics']))
            left, right = table(a_root, a, 'positions'), table(b_root, b, 'positions')
            frames_equal(left, right, ['ticker', 'bar'], ['ticker', 'bar', 'vremya', 'position'], tolerance=0.)
            arrays += left.ticker.nunique()
            for key, order in (('dni', ['ticker', 'den']), ('best5_reduced_days', ['ticker', 'den']),
                               ('best5_ranking', ['rank']), ('best5_selected', ['rank'])):
                frames_equal(table(a_root, a, key), table(b_root, b, key), order)
            if not name.startswith('control_'):
                compare_primary(a_root, a, b_root, b)
            views += 1
    return dict(status='PASS', money_views=views, position_arrays=arrays, max_metric_abs_error=max_error,
        historical_reruns=0, fit_calls=0,
        scope='immutable role-output matching; run each role saved semantic verifier separately')
