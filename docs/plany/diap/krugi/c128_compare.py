"""Saved C128 role parity after full immutable semantic audits, no strategies."""
import json
from pathlib import Path
import numbers
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical
from c128_saved import verify_artifacts
from c128_spec import CONTROL_IDS, ALL_IDS, strategy_for, views_for, CENTRES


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
            raise ValueError('C128 comparison keys differ: '+label)
        for key in a:
            numeric(a[key], b[key], label+'.'+str(key))
    elif isinstance(a, numbers.Real) and isinstance(b, numbers.Real):
        if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
            if type(a) is not type(b) or a != b:
                raise ValueError('C128 predicate differs: '+label)
        elif not np.isclose(a, b, rtol=0, atol=2e-12, equal_nan=True):
            raise ValueError('C128 money/numeric comparison differs: '+label)
    elif a != b:
        raise ValueError('C128 exact comparison differs: '+label)


def compare_frame(left, right, columns, label, keys):
    if not set(columns).issubset(left) or not set(columns).issubset(right) or len(left) != len(right):
        raise ValueError('C128 complete compared table/schema differs: '+label)
    left = left.sort_values(keys, kind='stable').reset_index(drop=True)
    right = right.sort_values(keys, kind='stable').reset_index(drop=True)
    for key in columns:
        a, b = left[key], right[key]
        if key in ('position', 'bar', 'acceptance_bar', 'source_bar', 'entry_bar', 'exit_bar'):
            pd.testing.assert_series_equal(a, b, check_dtype=False, check_exact=True, obj=label+'.'+key)
        elif pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            if not np.allclose(a.to_numpy(float, na_value=np.nan), b.to_numpy(float, na_value=np.nan),
                               rtol=0, atol=2e-12, equal_nan=True):
                raise ValueError('C128 complete numeric array differs: '+label+'.'+key)
        else:
            if not a.isna().equals(b.isna()):
                raise ValueError('C128 missing-value mask differs: '+label+'.'+key)
            pd.testing.assert_series_equal(a.dropna(), b.dropna(), check_dtype=False,
                check_names=False, check_exact=True, obj=label+'.'+key)


def independent_evidence(root, view, name):
    """Second saved reader uses independent C107 reducers."""
    from c104_artifacts import verify_table
    from c107_independent_metrics import metrics
    tables = {k: verify_table(root, v) for k, v in view['artifacts'].items()}
    strategy = name[5:7] if name in CENTRES else name[-2:]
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
        raise ValueError('C128 comparison requires two independent outputs')
    for root, role in zip(roots, ('author', 'independent')):
        if json.loads((root/'provenance.json').read_text())['provenance']['role'] != role:
            raise ValueError('C128 comparison role mismatch')
    maps = [manifests(root) for root in roots]
    if set(maps[0]) != set(maps[1]):
        raise ValueError('C128 role callback inventories differ')
    compared, arrays = 0, 0
    from c116_orders import DECISIONS, ORDERS, LEDGER
    from c118_sides import CROSSES, EVENING
    from c114_votes import EVENTS
    keys = dict(positions=['ticker','bar'],dni=['ticker','den'],events=['ticker','bar'],
        orders=['ticker','bar'],decisions=['ticker','bar'],
        crossings=['ticker','bar','direction'],
        evening=['ticker','day'],ledger=['ticker','bar'])
    columns = dict(positions=['ticker','bar','vremya','position'],
        dni=['ticker','den','net','eksp','vhody','oborot','komissiya'],events=EVENTS,
        orders=ORDERS,decisions=DECISIONS,ledger=LEDGER,
        crossings=CROSSES,evening=EVENING)
    for key in ('trades','best5_selected','best5_ranking'):
        keys[key] = ['ticker','vhod']
        columns[key] = ['ticker','vhod','vyhod','ves','rezultat','barov','cena_vhoda','cena_vyhoda']
    columns['best5_selected'].append('deduction_day')
    columns['best5_ranking'].extend(['rank','removed'])
    for name in maps[0]:
        for view_name, left in maps[0][name]['views'].items():
            right = maps[1][name]['views'][view_name]
            independent_evidence(roots[0], left, name)
            independent_evidence(roots[1], right, name)
            numeric(left['metrics'], right['metrics'], name+'/'+view_name)
            selected = columns if name not in CONTROL_IDS else {k: columns[k] for k in ('positions', 'dni')}
            if name=='C128:REF118-S5':
                keys['prior'] = ['ticker','den']
                selected = dict(selected,prior=['ticker','den','value'])
            elif name not in CONTROL_IDS and name!='C128:REF118-S6':
                keys['audit'] = ['ticker','bar','kind','detail']
                selected = dict(selected,audit=keys['audit'])
            for key, fields in selected.items():
                frames = [pd.read_parquet(within(root, view['artifacts'][key]['path']))
                          for root, view in zip(roots, (left, right))]
                compare_frame(*frames, fields, name+'/'+view_name+'/'+key, keys[key])
            arrays += len(pd.read_parquet(within(roots[0], left['artifacts']['positions']['path'])).ticker.unique())
            compared += 1
    if (compared, arrays) != (18, 306):
        raise ValueError('Incomplete C128 view/position inventory')
    from c128_reference import compare_reference
    refs = [compare_reference(root,m,numeric) for root,m in zip(roots,maps)]
    return dict(status='PASS', reference=refs, money_views=compared, position_arrays=arrays, audits=audits,
                fit_calls=0, strategy_calls=0, external_market_calls=0)
