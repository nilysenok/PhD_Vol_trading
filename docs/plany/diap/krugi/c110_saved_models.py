"""Constraint audit of persisted model witnesses; never calls fit or ETL."""
from fractions import Fraction
import hashlib
import math
import numbers
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c110_persistence import exact_string, strict_json


def exact_int(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError('Persisted core model field must be lossless integer')
    return int(value)


def round_even(n, d):
    if d <= 0:
        raise ValueError('Invalid exact model denominator')
    q, r = divmod(abs(n), d)
    q += int(2*r > d or (2*r == d and q % 2))
    return -q if n < 0 else q


def require_exact_core(value):
    if isinstance(value, dict):
        for item in value.values():
            require_exact_core(item)
    elif isinstance(value, list):
        for item in value:
            require_exact_core(item)
    elif isinstance(value, (float, bool)):
        raise ValueError('Float/bool in exact core model, even if coherently resealed')


def ticks(value):
    value = np.float64(value)
    with np.errstate(over='ignore', invalid='ignore'):
        divided = value/np.float64(1e-8)
    if not np.isfinite(value) or not np.isfinite(divided):
        raise ValueError('Saved selected label/tick nonfinite')
    return int(round(float(divided)))


def node_witness(node, residuals, bins, rows, depth, stage, path, evidence, updates):
    count, total = len(rows), sum(residuals[i] for i in rows)
    record = dict(stage=stage, path=path, count=count, residual_sum=total,
        membership_sha256=hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest())
    if set(node) == {'leaf'}:
        leaf = exact_int(node['leaf'])
        if leaf != round_even(total, 4*count):
            raise ValueError('Saved leaf not implied by selected residual witness')
        evidence.append(dict(record, leaf=leaf))
        updates.extend((i, leaf) for i in rows)
        return
    if set(node) != {'feature', 'boundary', 'left', 'right'} or depth >= 2:
        raise ValueError('Saved tree node schema/depth differs')
    f, k = exact_int(node['feature']), exact_int(node['boundary'])
    if not 0 <= f < 4 or not 0 <= k < 7:
        raise ValueError('Saved public feature/boundary outside X4 fixed grid')
    left = [i for i in rows if bins[i, f] <= k]
    right = [i for i in rows if bins[i, f] > k]
    if min(len(left), len(right)) < 100:
        raise ValueError('Saved split violates actual-row minleaf100')
    sl, sr = sum(residuals[i] for i in left), sum(residuals[i] for i in right)
    numerator = sl*sl*len(right)+sr*sr*len(left)
    denominator = len(left)*len(right)
    if numerator*count <= total*total*denominator:
        raise ValueError('Saved split is not strict improvement')
    common = math.gcd(numerator, denominator)
    evidence.append(dict(record, feature=f, boundary=k,
        gain_numerator=numerator//common, gain_denominator=denominator//common))
    node_witness(node['left'], residuals, bins, left, depth+1, stage, path+'L', evidence, updates)
    node_witness(node['right'], residuals, bins, right, depth+1, stage, path+'R', evidence, updates)


def audit_head(model, target, bins):
    required = {'f0', 'trees', 'trace', 'n', 'stages', 'min_leaf', 'train_predictions'}
    if set(model) != required or model['n'] != len(target) or model['stages'] != 32 or model['min_leaf'] != 100:
        raise ValueError('Saved tree-head schema/constants mismatch')
    if len(model['trees']) != 32 or model['f0'] != round_even(sum(target), len(target)):
        raise ValueError('Saved initial mean/stage count differs from selected target')
    predictions, all_trace = [model['f0']]*len(target), []
    for stage, tree in enumerate(model['trees']):
        residuals = [y-p for y, p in zip(target, predictions)]
        trace, updates = [], []
        node_witness(tree, residuals, bins, list(range(len(target))), 0, stage, '', trace, updates)
        all_trace.extend(sorted(trace, key=lambda x: (len(x['path']), x['path'])))
        if len(updates) != len(target) or len({i for i, _ in updates}) != len(target):
            raise ValueError('Saved tree membership incomplete/duplicated')
        for i, leaf in updates:
            predictions[i] += leaf
    if model['trace'] != all_trace or model['train_predictions'] != predictions:
        raise ValueError('Saved residual/gain/membership/prediction witness mismatch')


def audit_shrink(model, selected, target):
    if set(model) != {'n', 'sum', 'strength', 'prior_numerator', 'prior_denominator', 'cells', 'paper_cells'}:
        raise ValueError('Saved shrinkage core schema mismatch')
    if model['n'] != len(target) or model['sum'] != sum(target) or model['strength'] != 100:
        raise ValueError('Saved shrinkage global moments differ')
    strength, prior = 100, Fraction(sum(target), len(target))
    if (model['prior_numerator'], model['prior_denominator']) != (prior.numerator, prior.denominator):
        raise ValueError('Saved pooled prior mismatch')
    groups, members = [[0, 0] for _ in range(4)], {}
    for row, y in zip(selected.to_dict('records'), target):
        cell = 2*int(row['x1'] >= 4)+int(row['x0'] >= .5)
        group = groups[cell]
        group[0], group[1] = group[0]+1, group[1]+y
        item = members.setdefault(str(row['ticker']), [[0, 0] for _ in range(4)])[cell]
        item[0], item[1] = item[0]+1, item[1]+y
    expected_cells = []
    for n, s in groups:
        mean = (s+strength*prior)/(n+strength)
        expected_cells.append(dict(n=n, sum=s, numerator=mean.numerator, denominator=mean.denominator))
    if model['cells'] != expected_cells or set(model['paper_cells']) != set(members):
        raise ValueError('Saved cell sufficient-statistic/prior mismatch')
    for ticker, rows in members.items():
        expected = []
        for c, (n, s) in enumerate(rows):
            mean = Fraction(expected_cells[c]['numerator'], expected_cells[c]['denominator'])
            theta = (s+strength*mean)/(n+strength)
            expected.append(dict(n=n, sum=s, numerator=theta.numerator, denominator=theta.denominator))
        if model['paper_cells'][ticker] != expected:
            raise ValueError('Saved ticker-cell sufficient-statistic/prior mismatch')


def audited_snapshots(tables, name):
    models, samples = tables['model_states'], tables['samples']
    if models.year.duplicated().any():
        raise ValueError('Duplicate saved annual snapshot')
    result = {}
    for row in models.itertuples(index=False):
        year, n = exact_int(row.year), exact_int(row.n)
        cutoff = pd.Timestamp(year, 1, 1)
        if pd.Timestamp(row.cutoff) != cutoff:
            raise ValueError('Saved snapshot cutoff not Jan1')
        selected = samples.loc[(samples.strategy == name[:2])&(samples.status == 'closed')&
            (pd.to_datetime(samples.signal_time) >= pd.Timestamp('2014-01-01'))&
            (pd.to_datetime(samples.label_end) < cutoff)].sort_values(
                ['signal_time', 'ticker', 'sample_id'], kind='stable')
        ids = strict_json(row.selected_ids)
        if selected.sample_id.duplicated().any() or ids != selected.sample_id.tolist() or n != len(ids):
            raise ValueError('Saved selected whole IDs/support/cutoff mismatch')
        model = strict_json(row.model_json)
        require_exact_core(model)
        status = 'COLD_TRAIN' if n < 1000 else 'VALID'
        if row.status != status or (n < 1000 and model is not None):
            raise ValueError('Saved cold/valid state invalid; no error fallback')
        if n >= 1000:
            target = [ticks(y) for y in selected.y_exc]
            bins = selected[[f'b{i}' for i in range(4)]].to_numpy(dtype=np.int64)
            if name.endswith('-1'):
                if set(model) != {'Y', 'U'}:
                    raise ValueError('Both mandatory heads must exist')
                audit_head(model['Y'], target, bins)
                audit_head(model['U'], [1000000*exact_string(u) for u in selected.utility], bins)
            else:
                audit_shrink(model, selected, target)
        snapshot = dict(name=name, year=year, cutoff=cutoff, selected_ids=ids, n=n, status=status, model=model)
        if hashlib.sha256(canonical(snapshot).encode()).hexdigest() != row.model_id:
            raise ValueError('Saved effective snapshot identity differs')
        snapshot['model_id'] = row.model_id
        result[year] = snapshot
    return result
