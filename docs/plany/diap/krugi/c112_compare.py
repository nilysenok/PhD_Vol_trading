"""Saved C112 role parity after full immutable semantic audits, no strategies."""
import json
from pathlib import Path
import numbers
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical
from c112_saved import verify_artifacts
from c112_spec import CENTRES


def selected_root(path):
    root = Path(path)
    value = json.loads((root/'result.json').read_text())
    return root/'selected' if value.get('selected') == 'selected' else root


def manifests(root):
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    return {e['name']: json.loads(within(root, e['manifest']).read_text())
            for e in events if e['status'] == 'SUCCESS'}


def numeric(a, b, label):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError('C112 comparison keys differ: '+label)
        for key in a:
            numeric(a[key], b[key], label+'.'+str(key))
    elif isinstance(a, numbers.Real) and isinstance(b, numbers.Real):
        if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
            if type(a) is not type(b) or a != b:
                raise ValueError('C112 predicate differs: '+label)
        elif not np.isclose(a, b, rtol=0, atol=2e-12, equal_nan=True):
            raise ValueError('C112 money/numeric comparison differs: '+label)
    elif a != b:
        raise ValueError('C112 exact comparison differs: '+label)


def compare_frame(left, right, columns, label, keys):
    if not set(columns).issubset(left) or not set(columns).issubset(right) or len(left) != len(right):
        raise ValueError('C112 complete compared table/schema differs: '+label)
    left = left.sort_values(keys, kind='stable').reset_index(drop=True)
    right = right.sort_values(keys, kind='stable').reset_index(drop=True)
    for key in columns:
        a, b = left[key], right[key]
        if key in ('position', 'bar', 'acceptance_bar', 'source_bar', 'entry_bar', 'exit_bar'):
            pd.testing.assert_series_equal(a, b, check_dtype=False, check_exact=True, obj=label+'.'+key)
        elif pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            if not np.allclose(a.to_numpy(float, na_value=np.nan), b.to_numpy(float, na_value=np.nan),
                               rtol=0, atol=2e-12, equal_nan=True):
                raise ValueError('C112 complete numeric array differs: '+label+'.'+key)
        else:
            if not a.isna().equals(b.isna()):
                raise ValueError('C112 missing-value mask differs: '+label+'.'+key)
            pd.testing.assert_series_equal(a.dropna(), b.dropna(), check_dtype=False,
                check_names=False, check_exact=True, obj=label+'.'+key)


def independent_evidence(root, view, name):
    """Second saved reader uses independent C110 source and C107 reducers."""
    from c104_artifacts import verify_table
    from c110_independent_saved_source import verify as check_source
    from c107_independent_metrics import metrics
    tables = {k: verify_table(root, v) for k, v in view['artifacts'].items()}
    strategy = name[5:7] if name in CENTRES else name[-2:]
    if name in CENTRES:
        check_source(tables, strategy, view['metadata']['input_bar_inventory'])
    if tables['trades'].empty:
        # Legacy parquet has no inferred datetime type when there are zero rows.
        tables['trades'] = tables['trades'].astype({'vhod': 'datetime64[ns]', 'vyhod': 'datetime64[ns]'})
    rate = tables['rate']
    market = dict(stavka=pd.Series(rate.rate.to_numpy(), index=pd.DatetimeIndex(rate.date)),
                  bumagi=sorted(tables['positions'].ticker.unique()))
    actual = {k: v for k, v in view['metrics'].items() if k != 'primary_screen'}
    numeric(actual, metrics(market, tables, strategy), name+'/independent saved metrics')


def compare_saved(author, independent):
    audits = dict(author=verify_artifacts(author), independent=verify_artifacts(independent))
    roots = selected_root(author), selected_root(independent)
    if roots[0].resolve() == roots[1].resolve():
        raise ValueError('C112 comparison requires two independent outputs')
    for root, role in zip(roots, ('author', 'independent')):
        if json.loads((root/'provenance.json').read_text())['provenance']['role'] != role:
            raise ValueError('C112 comparison role mismatch')
    maps = [manifests(root) for root in roots]
    if set(maps[0]) != set(maps[1]):
        raise ValueError('C112 role callback inventories differ')
    compared, arrays = 0, 0
    keys = {'positions': ['ticker', 'bar'], 'dni': ['ticker', 'den'], 'events': ['ticker', 'bar'],
        'source_freeze': ['ticker', 'source_bar'], 'waiting': ['ticker', 'bar'],
        'decisions': ['ticker', 'bar', 'phase', 'action'], 'instructions': ['ticker', 'bar'],
        'ledger': ['ticker', 'bar'], 'campaigns': ['ticker', 'entry_bar'], 'modes': ['ticker', 'entry_bar']}
    columns = {'positions': ['ticker', 'bar', 'vremya', 'position'],
        'dni': ['ticker', 'den', 'net', 'eksp', 'vhody', 'oborot', 'komissiya'],
        'events': ['ticker', 'source_id', 'bar', 'signal_start', 'signal_time', 'signal_date',
                   'source_ready', 'quota_burned', 'common_ready', 'admission_ready', 'L_star', 'A14', 'Vbar20', 'A20', 'Q0'],
        'source_freeze': ['ticker', 'source_id', 'source_bar', 'source_time', 'source_open', 'source_high',
            'source_low', 'source_close', 'source_volume', 'frozen_level', 'domain_checked', 'actual_free', 'window_ready'],
        'waiting': ['ticker', 'bar', 'decision_time', 'source_id', 'bar_start', 'current_date',
            'source_date', 'state_before', 'state_after', 'followup_bar', 'policy_id', 'positive', 'expired', 'count', 'retested', 'pending', 'position'],
        'decisions': ['ticker', 'source_id', 'source_bar', 'acceptance_bar', 'bar', 'decision_time',
            'phase', 'decision_id', 'reason', 'source_time', 'acceptance_time', 'policy_id', 'mode', 'variant', 'action', 'predicate', 'B', 'D', 'observed_low', 'observed_close', 'L_star'],
        'instructions': ['ticker', 'source_id', 'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time',
            'bar', 'decision_time', 'target', 'mode', 'variant'],
        'ledger': ['ticker', 'bar', 'timestamp', 'old_x', 'x', 'delta_x', 'fee', 'price', 'source_id',
            'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time', 'mode', 'variant', 'cap'],
        'campaigns': ['ticker', 'source_id', 'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time',
            'entry_bar', 'entry', 'exit_bar', 'exit', 'status', 'cap', 'mode', 'variant'],
        'modes': ['ticker', 'source_id', 'source_bar', 'source_time', 'acceptance_bar', 'acceptance_time',
            'entry_bar', 'entry', 'mode', 'variant', 'cap']}
    for name in maps[0]:
        for view_name, left in maps[0][name]['views'].items():
            right = maps[1][name]['views'][view_name]
            independent_evidence(roots[0], left, name)
            independent_evidence(roots[1], right, name)
            numeric(left['metrics'], right['metrics'], name+'/'+view_name)
            selected = columns if name in CENTRES else {k: columns[k] for k in ('positions', 'dni')}
            for key, fields in selected.items():
                frames = [pd.read_parquet(within(root, view['artifacts'][key]['path']))
                          for root, view in zip(roots, (left, right))]
                compare_frame(*frames, fields, name+'/'+view_name+'/'+key, keys[key])
            arrays += len(pd.read_parquet(within(roots[0], left['artifacts']['positions']['path'])).ticker.unique())
            compared += 1
    if (compared, arrays) != (14, 238):
        raise ValueError('Incomplete C112 view/position inventory')
    return dict(status='PASS', money_views=compared, position_arrays=arrays, audits=audits,
                fit_calls=0, strategy_calls=0, external_market_calls=0)
