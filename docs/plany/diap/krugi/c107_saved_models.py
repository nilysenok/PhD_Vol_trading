"""Saved-model arithmetic/traversal audit. Never calls fit or searches splits."""
import hashlib
import json
import math
import numbers
import numpy as np
import pandas as pd
from c107_spec import MIN_TRAIN, CLASS_MIN, STAGES, MIN_LEAF, EDGES


def integer(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError('Model fixed-point field must be an exact JSON integer')
    return value


def decimal(value):
    if isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, str):
        number = int(value)
        if str(number) == value:
            return number
    raise ValueError('Fixed-point evidence must be canonical integer/decimal string')


def rounded(numerator, denominator):
    q, r = divmod(abs(int(numerator)), int(denominator))
    if 2*r > denominator or (2*r == denominator and q % 2):
        q += 1
    return -q if numerator < 0 else q


def saved_bins(values):
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite selected valid model feature')
    return np.column_stack([np.searchsorted(edges, values[:, j], side='left')
                            for j, edges in enumerate(EDGES)]).astype(np.int16)


def checked_node(node, rows, bins, residual, depth, stage, path, traces, seen, leaves):
    key = (stage, path)
    if key not in traces or key in seen:
        raise ValueError('Missing/duplicate saved node membership evidence')
    seen.add(key)
    item = traces[key]
    total, n = sum(int(residual[i]) for i in rows), len(rows)
    digest = hashlib.sha256(np.asarray(rows, dtype='<i4').tobytes()).hexdigest()
    if decimal(item['count']) != n or decimal(item['residual_sum']) != total or item['membership_sha256'] != digest:
        raise ValueError('Saved node count/residual sum/membership differs from training rows')
    if set(node) == {'leaf'}:
        value = integer(node['leaf'])
        if value != rounded(total, 4*n) or decimal(item['leaf']) != value:
            raise ValueError('Saved leaf does not equal quarter-shrunk rational mean')
        leaves.append((rows, value))
        return
    if set(node) != {'feature', 'boundary', 'left', 'right'} or depth >= 2:
        raise ValueError('Invalid depth2 tree node structure')
    feature, boundary = integer(node['feature']), integer(node['boundary'])
    if not 0 <= feature < 8 or not 0 <= boundary < 7 or (item['feature'], item['boundary']) != (feature, boundary):
        raise ValueError('Invalid saved split feature/boundary')
    mask = bins[rows, feature] <= boundary
    left, right = rows[mask], rows[~mask]
    nl, nr = len(left), len(right)
    if min(nl, nr) < MIN_LEAF:
        raise ValueError('Split violates fixed minleaf100')
    sl, sr = sum(int(residual[i]) for i in left), sum(int(residual[i]) for i in right)
    numerator, denominator = sl*sl*nr+sr*sr*nl, nl*nr
    gcd = math.gcd(numerator, denominator)
    if (numerator*n <= total*total*denominator or decimal(item['gain_numerator']) != numerator//gcd
            or decimal(item['gain_denominator']) != denominator//gcd):
        raise ValueError('Saved chosen split has wrong/nonpositive rational improvement')
    checked_node(node['left'], left, bins, residual, depth+1, stage, path+'L', traces, seen, leaves)
    checked_node(node['right'], right, bins, residual, depth+1, stage, path+'R', traces, seen, leaves)


def verify_model(model, training, name):
    if (model.get('n') != len(training) or model.get('stages') != STAGES
            or model.get('min_leaf') != MIN_LEAF or len(model.get('trees', [])) != STAGES):
        raise ValueError('Production model cardinality/stages/minleaf mismatch')
    bins = saved_bins(training[[f'x{i}' for i in range(8)]].to_numpy(float))
    if not np.array_equal(bins, training[[f'b{i}' for i in range(8)]].to_numpy(int)):
        raise ValueError('Persisted training bins differ from fixed edges')
    y = training.y_exc.to_numpy(float)
    with np.errstate(over='ignore', invalid='ignore'):
        ticks = [100000000 if x > 0 else 0 for x in y] if name.endswith('-2') else [int(round(float(x/1e-8))) for x in y]
    if [decimal(x) for x in training.target_ticks] != ticks:
        raise ValueError('Stored target ticks differ from UNIT EXCESS teacher')
    f0 = integer(model['f0'])
    if f0 != rounded(sum(ticks), len(ticks)):
        raise ValueError('Model F0 does not equal rounded selected mean')
    traces = {(int(x['stage']), str(x['path'])): x for x in model.get('trace', [])}
    if len(traces) != len(model.get('trace', [])):
        raise ValueError('Duplicate saved model trace key')
    prediction = np.full(len(ticks), f0, dtype=object)
    rows = np.arange(len(ticks), dtype=np.int32)
    target, seen = np.asarray(ticks, dtype=object), set()
    for stage, tree in enumerate(model['trees']):
        leaves = []
        checked_node(tree, rows, bins, target-prediction, 0, stage, '', traces, seen, leaves)
        for members, value in leaves:
            prediction[members] += value
    if seen != set(traces) or ('train_predictions' in model and model['train_predictions'] != [int(x) for x in prediction]):
        raise ValueError('Model trace coverage/training traversal mismatch')


def annual_models(tables, name, policy_years):
    years, trees, paper, training = (tables[key] for key in ('model_years', 'model_trees', 'paper_campaigns', 'model_training'))
    if (set(years.year) != set(policy_years) or len(years) != len(policy_years)
            or set(trees.year) != set(years.year) or len(trees) != len(years)):
        raise ValueError('Complete caller-specified annual model/no-fit records required')
    models = {}
    for year in sorted(policy_years):
        info = years[years.year == year].iloc[0]
        cutoff = pd.Timestamp(year=year, month=1, day=1)
        eligible = paper[(paper.centre_id == name)&paper.defined.astype(bool)&(paper.status == 'closed')
            &(pd.to_datetime(paper.label_end) < cutoff)&(pd.to_datetime(paper.signal_time) >= pd.Timestamp('2014-01-01'))]
        eligible = eligible.sort_values(['signal_time', 'ticker', 'centre_id'], kind='stable')
        chosen = training[training.year == year].sort_values('selected_order')
        if chosen.sample_id.tolist() != eligible.sample_id.tolist() or len(chosen) != int(info.n):
            raise ValueError('Annual training omitted/reordered eligible closed samples')
        if not np.array_equal(chosen.selected_order.to_numpy(), np.arange(len(chosen))):
            raise ValueError('Annual selected-order evidence incomplete')
        for field in ('signal_time', 'ticker', 'centre_id', 'label_end', 'y_exc', *[f'x{i}' for i in range(8)]):
            if not chosen[field].reset_index(drop=True).equals(eligible[field].reset_index(drop=True)):
                raise ValueError('Annual training fields differ from closed paper pool: '+field)
        finite = np.isfinite(chosen[[f'x{i}' for i in range(8)]].to_numpy(float)).all() and np.isfinite(chosen.y_exc.to_numpy(float)).all()
        positive, negative = int((chosen.y_exc > 0).sum()), int((chosen.y_exc <= 0).sum())
        expected = finite and len(chosen) >= MIN_TRAIN and (not name.endswith('-2') or min(positive, negative) >= CLASS_MIN)
        expected_positive, expected_negative = (positive, negative) if finite else (0, 0)
        if bool(info.valid) != expected or int(info.positive_count) != expected_positive or int(info.negative_count) != expected_negative:
            raise ValueError('Annual support/class/no-fit state differs from selected pool')
        encoded = trees.loc[trees.year == year, 'model_json'].iloc[0]
        model = json.loads(encoded)
        if expected:
            if model is None or hashlib.sha256(encoded.encode()).hexdigest() != info.model_sha256:
                raise ValueError('Missing/current model snapshot digest mismatch')
            verify_model(model, chosen, name)
            models[year] = model
        elif model is not None or pd.notna(info.model_sha256):
            raise ValueError('No-fit year contains a stale model fallback')
    return models


def predict(model, bins):
    value = integer(model['f0'])
    for tree in model['trees']:
        node = tree
        while 'leaf' not in node:
            node = node['left'] if bins[node['feature']] <= node['boundary'] else node['right']
        value += integer(node['leaf'])
    return value


def verify_predictions(tables, models, name):
    clocks = tables['opportunities']
    lookup = {(pd.Timestamp(row.signal_time), row.ticker): row for row in clocks.itertuples(index=False)}
    expected = prediction_keys(tables, models, name)
    seen = set()
    for row in tables['model_predictions'].itertuples(index=False):
        year, clock = int(row.year), pd.Timestamp(row.clock)
        key = (clock, row.ticker, year, row.role)
        if key in seen or key not in expected:
            raise ValueError('Duplicate/unexpected prediction role or active snapshot')
        seen.add(key)
        if year not in models or row.fit_id != f'{name}:{year}' or year > clock.year:
            raise ValueError('Prediction used unknown/future model snapshot')
        own = lookup.get((clock, row.ticker))
        if own is None or not own.ready:
            raise ValueError('Prediction lacks defined causal opportunity inputs')
        bins = [int(getattr(row, f'b{i}')) for i in range(8)]
        if bins != [int(getattr(own, f'b{i}')) for i in range(8)] or not all(0 <= x < 8 for x in bins):
            raise ValueError('Prediction used wrong/current bin vector')
        if decimal(row.score_ticks) != predict(models[year], bins):
            raise ValueError('Saved prediction differs from immutable tree traversal')
        if row.role == 'current_entry' and year != clock.year:
            raise ValueError('New opportunity used old-year fallback')
    if seen != expected:
        raise ValueError('Incomplete current/active prediction cohort evidence')


def prediction_keys(tables, models, name):
    clocks = tables['opportunities']
    expected = {(pd.Timestamp(row.signal_time), row.ticker, pd.Timestamp(row.signal_time).year, 'current_entry')
                for row in clocks.itertuples(index=False)
                if row.ready and pd.Timestamp(row.signal_time).year in models}
    if not name.endswith('-3'):
        return expected
    campaigns = tables['campaigns']
    for clock, group in clocks.groupby('signal_time', sort=False):
        if len(group) != 17 or not group.ready.astype(bool).all() or not group.joint_ready.astype(bool).all():
            continue
        clock = pd.Timestamp(clock)
        if campaigns.empty:
            continue
        exits = pd.to_datetime(campaigns.get('exit', pd.Series(pd.NaT, index=campaigns.index)))
        active = campaigns[(pd.to_datetime(campaigns.entry) < clock)
            & (exits.isna() | (exits >= clock))]
        for year in set(active.model_year.astype(int)):
            expected.update((clock, ticker, year, 'active_snapshot') for ticker in group.ticker)
    return expected
