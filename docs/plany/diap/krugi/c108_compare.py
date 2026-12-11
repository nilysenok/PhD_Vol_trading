"""Separate saved-only C108 monetary comparison, no producer/model imports."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical


def index_views(out):
    root = Path(out)
    result = json.loads((root/'result.json').read_text())
    root = root/'selected' if result.get('selected') == 'selected' else root
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    views = {}
    for event in events:
        if event['status'] != 'SUCCESS':
            continue
        manifest = json.loads(within(root, event['manifest']).read_text())
        for view_name, view in manifest['views'].items():
            views[(event['name'], view_name)] = (root, view)
    return views


def compare_values(left, right, path='root'):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise ValueError('Saved comparison keys differ at '+path)
        for key in left:
            compare_values(left[key], right[key], path+'.'+str(key))
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            raise ValueError('Saved comparison length differs at '+path)
        for i, (a, b) in enumerate(zip(left, right)):
            compare_values(a, b, path+'.'+str(i))
    elif isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if np.isnan(left) and np.isnan(right):
            return
        if not np.isclose(left, right, rtol=0., atol=1e-10):
            raise ValueError('Saved numerical comparison differs at '+path)
    elif left != right:
        raise ValueError('Saved comparison differs at '+path)


def compare_table(a, b, key):
    keys = [x for x in ('ticker', 'bar', 'den', 'date', 'vremya', 'sample_id', 'year', 'head', 'selected_order')
            if x in a and x in b]
    a = a.sort_values(keys, kind='stable').reset_index(drop=True) if keys else a.reset_index(drop=True)
    b = b.sort_values(keys, kind='stable').reset_index(drop=True) if keys else b.reset_index(drop=True)
    if set(a.columns) != set(b.columns) or len(a) != len(b):
        raise ValueError('Saved '+key+' schema/row inventory differs')
    for column in a:
        x, y = a[column], b[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.to_numpy(dtype=float, na_value=np.nan),
                               y.to_numpy(dtype=float, na_value=np.nan), rtol=0., atol=1e-10, equal_nan=True):
                raise ValueError('Saved '+key+'.'+column+' differs')
        elif not x.fillna('').astype(str).equals(y.fillna('').astype(str)):
            raise ValueError('Saved '+key+'.'+column+' differs')


def compare_saved(author, independent):
    from c108_reproduce import verify_artifacts
    verify_artifacts(author)
    from c108_independent_archive import load_saved_views
    # Independent semantic verification is a separate required CHECK. The
    # public adapter itself reads immutable saved bytes only, no own book/fit.
    a = index_views(author)
    b = load_saved_views(independent)
    if set(a) != set(b) or len(a) != 14:
        raise ValueError('Saved comparison requires both full14-view inventories')
    tables = ('positions', 'dni', 'trades', 'rate', 'best5_ranking',
              'best5_selected', 'best5_reduced_days')
    for name in sorted(a):
        ar, av = a[name]
        bv = b[name]
        compare_values(av['metrics'], bv['metrics'], str(name)+'.metrics')
        for table in tables:
            x = pd.read_parquet(within(ar, av['artifacts'][table]['path']))
            y = bv['tables'][table]
            compare_table(x, y, str(name)+'.'+table)
    return dict(status='PASS', saved_money_views=14, historical_reruns=0,
                model_comparison='independent synthetic model/teacher/state proof; money comparison full saved tables')
