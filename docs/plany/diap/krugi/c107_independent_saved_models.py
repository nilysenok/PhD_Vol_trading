"""Saved-only tree traversal/residual audit; never fits or searches splits."""
from fractions import Fraction
import hashlib
import json
import numbers
import re
import numpy as np
import pandas as pd
from c107_independent_fit import bin_features, target_ticks, round_even_ratio, predict_integer


def integer(value, decimal=False):
    if decimal and isinstance(value, str) and re.fullmatch(r'-?(0|[1-9][0-9]*)', value):
        return int(value)
    if isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    raise ValueError('canonical integer required; float coercion forbidden')


def _schema(model, n):
    for key, expected in [('n', n), ('stages', 32), ('min_leaf', 100)]:
        if integer(model[key]) != expected:
            raise ValueError('model architecture/support metadata corrupt')
    integer(model['f0'])
    def tree(node):
        for key in ('leaf', 'feature', 'boundary'):
            if key in node:
                integer(node[key])
        if 'leaf' not in node:
            tree(node['left'])
            tree(node['right'])
    for node in model['trees']:
        tree(node)
    for row in model['trace']:
        for key in ('stage', 'count', 'residual_sum', 'gain_numerator', 'gain_denominator', 'leaf', 'feature', 'boundary'):
            if key in row:
                integer(row[key])


def _audit_tree(node, rows, bins, residual, stage, path, trace):
    n, total = len(rows), sum(residual[i] for i in rows)
    record = trace.get((stage, path))
    if n == 0 or record is None:
        raise ValueError('missing tree membership trace')
    digest = hashlib.sha256(np.asarray(rows, dtype='<i4').tobytes()).hexdigest()
    if record['count'] != n or record['residual_sum'] != total or record['membership_sha256'] != digest:
        raise ValueError('tree membership/residual corruption')
    if 'leaf' in node:
        if set(node) != {'leaf'} or node['leaf'] != round_even_ratio(total, 4*n) or record.get('leaf') != node['leaf']:
            raise ValueError('leaf residual rounding corruption')
        return {i: node['leaf'] for i in rows}
    if len(path) >= 2:
        raise ValueError('tree depth exceeds2')
    f, k = node['feature'], node['boundary']
    if set(node) != {'feature', 'boundary', 'left', 'right'} or not 0 <= f < 8 or not 0 <= k < 7:
        raise ValueError('invalid split coordinates')
    if record.get('feature') != f or record.get('boundary') != k:
        raise ValueError('split trace differs from immutable tree')
    left = [i for i in rows if bins[i][f] <= k]
    right = [i for i in rows if bins[i][f] > k]
    if min(len(left), len(right)) < 100:
        raise ValueError('split violates minleaf100')
    sl, sr = sum(residual[i] for i in left), sum(residual[i] for i in right)
    gain = Fraction(sl*sl, len(left))+Fraction(sr*sr, len(right))
    if gain <= Fraction(total*total, n):
        raise ValueError('split lacks strict positive improvement')
    if Fraction(record['gain_numerator'], record['gain_denominator']) != gain:
        raise ValueError('chosen split exact gain corruption')
    return (_audit_tree(node['left'], left, bins, residual, stage, path+'L', trace)
            | _audit_tree(node['right'], right, bins, residual, stage, path+'R', trace))


def audit_model(model, bins, targets):
    n = len(targets)
    _schema(model, n)
    if model['f0'] != round_even_ratio(sum(targets), n) or len(model['trees']) != 32:
        raise ValueError('model initial constant/stages corrupt')
    trace = {(int(r['stage']), r['path']): r for r in model['trace']}
    if len(trace) != len(model['trace']):
        raise ValueError('duplicate tree trace')
    def count_nodes(node):
        return 1 if 'leaf' in node else 1+count_nodes(node['left'])+count_nodes(node['right'])
    if len(trace) != sum(count_nodes(tree) for tree in model['trees']):
        raise ValueError('extra or missing tree trace records')
    prediction = [model['f0']]*n
    for stage, tree in enumerate(model['trees']):
        residual = [y-f for y, f in zip(targets, prediction)]
        updates = _audit_tree(tree, list(range(n)), bins, residual, stage, '', trace)
        prediction = [f+updates[i] for i, f in enumerate(prediction)]
    if prediction != predict_integer(model, bins):
        raise ValueError('tree predictions disagree with traversal')


def verify_models(tables, name, policy_years):
    years, tree_rows, training = tables['model_years'], tables['model_trees'], tables['model_training']
    if (sorted(years['year'].tolist()) != list(policy_years) or
            sorted(tree_rows['year'].tolist()) != list(policy_years)):
        raise ValueError('declared annual snapshots required exactly once')
    models = {}
    for _, row in years.iterrows():
        year = int(row['year'])
        chosen = training.loc[training['year'] == year].sort_values('selected_order')
        if len(chosen) != int(row['n']) or chosen['sample_id'].duplicated().any():
            raise ValueError('annual selected count/IDs mismatch')
        if chosen['selected_order'].tolist() != list(range(len(chosen))):
            raise ValueError('annual selected order missing')
        cutoff = pd.Timestamp(year, 1, 1)
        if len(chosen) and not (pd.to_datetime(chosen['label_end']) < cutoff).all():
            raise ValueError('annual label cutoff violated')
        encoded = tree_rows.loc[tree_rows['year'] == year, 'model_json']
        if len(encoded) != 1:
            raise ValueError('missing annual model JSON')
        text = str(encoded.iloc[0])
        model = json.loads(text)
        if not bool(row['valid']):
            if model is not None or not str(row['reason']):
                raise ValueError('nofit must preserve reason/null model')
            finite = np.isfinite(chosen[['x'+str(i) for i in range(8)]].to_numpy(float)).all()
            finite = finite and np.isfinite(chosen['y_exc'].to_numpy(float)).all()
            classes = not name.endswith('-2') or min(sum(chosen['y_exc']>0), sum(chosen['y_exc']<=0)) >= 200
            if finite and len(chosen) >= 1000 and classes:
                raise ValueError('unsupported nofit despite valid support')
            continue
        if len(chosen) < 1000 or model is None:
            raise ValueError('valid annual model lacks support')
        if hashlib.sha256(text.encode()).hexdigest() != row['model_sha256']:
            raise ValueError('annual immutable model hash differs')
        features = chosen[['x'+str(i) for i in range(8)]].to_numpy(float)
        bins, ticks = bin_features(features), target_ticks(chosen['y_exc'], name.endswith('-2'))
        stored = [[integer(v) for v in row] for row in chosen[['b'+str(i) for i in range(8)]].to_numpy()]
        if bins != stored:
            raise ValueError('stored train feature bins corrupt')
        if ticks != [integer(v, decimal=True) for v in chosen['target_ticks']]:
            raise ValueError('stored train target ticks corrupt')
        if name.endswith('-2') and min(sum(chosen['y_exc'] > 0), sum(chosen['y_exc'] <= 0)) < 200:
            raise ValueError('class support violated')
        audit_model(model, bins, ticks)
        models[str(row['fit_id'])] = model
    for _, row in tables['model_predictions'].iterrows():
        if pd.isna(row['score_ticks']):
            continue
        model = models.get(str(row['fit_id']))
        if model is None:
            raise ValueError('prediction references absent/nofit model')
        score = predict_integer(model, [[integer(row['b'+str(i)]) for i in range(8)]])[0]
        if score != integer(row['score_ticks'], decimal=True):
            raise ValueError('saved forecast score corrupt')
    return models


def verify_prediction_inventory(tables, name):
    opportunities, predictions = tables['opportunities'], tables['model_predictions']
    valid = set(tables['model_years'].loc[tables['model_years']['valid'], 'year'])
    expected = set()
    for row in opportunities.itertuples(index=False):
        clock, year = pd.Timestamp(row.signal_time), integer(row.model_year)
        available = bool(row.ready) and year in valid
        if available:
            expected.add((clock, row.ticker, year, 'current_entry'))
            integer(row.score_ticks, decimal=True)
        elif pd.notna(row.score_ticks):
            raise ValueError('unavailable current opportunity has a stale forecast')
    if name.endswith('-3'):
        campaigns = tables['campaigns']
        for clock, group in opportunities.groupby('signal_time', sort=False):
            clock = pd.Timestamp(clock)
            if len(group) != 17 or not group['ready'].all() or not group['joint_ready'].all():
                continue
            if campaigns.empty:
                continue
            active = campaigns.loc[(pd.to_datetime(campaigns['entry']) < clock) &
                (pd.to_datetime(campaigns['exit']).isna() | (pd.to_datetime(campaigns['exit']) >= clock))]
            for year in set(active['model_year']):
                for ticker in group['ticker']:
                    expected.add((clock, ticker, integer(year), 'active_snapshot'))
    actual = []
    for row in predictions.itertuples(index=False):
        integer(row.score_ticks, decimal=True)
        actual.append((pd.Timestamp(row.clock), row.ticker, integer(row.year), row.role))
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('missing/duplicate/stale forecast role cohort')
