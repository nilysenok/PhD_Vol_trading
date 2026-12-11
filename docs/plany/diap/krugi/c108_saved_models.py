"""Saved C108 continuous heads: no ETL, strategy execution or fitting."""
import json
import hashlib
import math
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c108_models import bin_features, target_ticks, predict_integer, round_even_ratio
from c108_spec import heads, MIN_TRAIN


def selected(frame, name, year, head):
    if frame.empty:
        return frame.copy()
    mask = ((frame.centre_id == name)&frame.defined.astype(bool)&frame.label_end.notna()
        &(pd.to_datetime(frame.label_end) < pd.Timestamp(f'{year}-01-01'))
        &(pd.to_datetime(frame.signal_time) >= pd.Timestamp('2014-01-01')))
    order = ['signal_time', 'ticker', 'paper_id', 'node_time'] if head == 'continuation' else [
        'signal_time', 'ticker', 'centre_id']
    return frame.loc[mask].sort_values(order, kind='stable').reset_index(drop=True)


def head_values(frame, head):
    width = 12 if head == 'continuation' else 8
    x = frame[[f'x{i}' for i in range(width)]].to_numpy(float)
    if head == 'scaled':
        x = np.column_stack((x, frame.a, frame.fee_scaled))
    column = dict(scaled='scaled', exc='y_exc', nominal='N', duration='D', fresh='y_exc', continuation='y_cont')[head]
    y = frame[column].to_numpy(float)
    return x, y, 'CONT' if head == 'continuation' else 'M1' if head == 'scaled' else 'BASE'


def check_tree(node, bins, residual, rows, evidence, stage, path=''):
    total, count = sum(int(residual[i]) for i in rows), len(rows)
    trace = evidence.pop((stage, path))
    digest = hashlib.sha256(np.asarray(rows, dtype='<i4').tobytes()).hexdigest()
    if trace['count'] != count or int(trace['residual_sum']) != total or trace['membership_sha256'] != digest:
        raise ValueError('Saved stage membership/residual arithmetic mismatch')
    if 'leaf' in node:
        value = round_even_ratio(total, 4*count)
        if int(node['leaf']) != value or int(trace['leaf']) != value:
            raise ValueError('Saved shrinkage leaf differs from exact residual mean')
        return [(rows, value)]
    feature, boundary = int(node['feature']), int(node['boundary'])
    if feature != trace['feature'] or boundary != trace['boundary'] or len(path) >= 2:
        raise ValueError('Saved split/depth trace mismatch')
    mask = bins[rows, feature] <= boundary
    left, right = rows[mask], rows[~mask]
    if min(len(left), len(right)) < 100:
        raise ValueError('Saved split violates min_leaf100')
    sl, sr = sum(int(residual[i]) for i in left), sum(int(residual[i]) for i in right)
    numerator = sl*sl*len(right)+sr*sr*len(left)
    denominator = len(left)*len(right)
    divisor = math.gcd(numerator, denominator)
    if (numerator*count <= total*total*denominator or
            int(trace['gain_numerator']) != numerator//divisor or
            int(trace['gain_denominator']) != denominator//divisor):
        raise ValueError('Saved split gain does not strictly improve exact parent mean')
    return (check_tree(node['left'], bins, residual, left, evidence, stage, path+'L')+
            check_tree(node['right'], bins, residual, right, evidence, stage, path+'R'))


def check_model(model, bins, ticks):
    if model['stages'] != 32 or model['min_leaf'] != 100 or len(model['trees']) != 32 or model['n'] != len(ticks):
        raise ValueError('Saved model changed frozen32/minleaf100 dimensions')
    if model['features'] != bins.shape[1]:
        raise ValueError('Saved model feature dimensions changed')
    if int(model['f0']) != round_even_ratio(sum(ticks), len(ticks)):
        raise ValueError('Saved F0 differs from target mean')
    prediction = np.full(len(ticks), int(model['f0']), dtype=object)
    target = np.asarray(ticks, dtype=object)
    evidence = {(int(x['stage']), x['path']): x for x in model['trace']}
    if len(evidence) != len(model['trace']):
        raise ValueError('Duplicate saved node trace')
    rows = np.arange(len(ticks), dtype=np.int32)
    for stage, tree in enumerate(model['trees']):
        residual = target-prediction
        for members, value in check_tree(tree, bins, residual, rows, evidence, stage):
            prediction[members] += value
    if [int(x) for x in prediction] != model['train_predictions']:
        raise ValueError('Saved training predictions changed')
    if evidence:
        raise ValueError('Unreachable extra saved trace nodes')


def annual_models(tables, name, years, ablation=False):
    rows, trees, journal = tables['model_years'], tables['model_trees'], tables['model_training']
    expected = {(int(y), h) for y in years for h in heads(name, ablation)}
    actual = {(int(r.year), r.head) for r in rows.itertuples()}
    if actual != expected or len(rows) != len(expected) or len(trees) != len(expected):
        raise ValueError('Saved annual head inventory differs from caller years')
    result = {}
    for year, head in sorted(expected):
        record = rows[(rows.year == year)&(rows['head'] == head)].iloc[0]
        pool = tables['continuation_nodes'] if head == 'continuation' else tables['paper_campaigns']
        chosen = selected(pool, name, year, head)
        if int(record.n) != len(chosen) or json.loads(record.selected_ids) != chosen.sample_id.tolist():
            raise ValueError('Saved annual selection differs from strict closed-label pool')
        encoded = trees[(trees.year == year)&(trees['head'] == head)].iloc[0].model_json
        model = json.loads(encoded)
        if not bool(record.valid):
            if model is not None:
                raise ValueError('No-fit saved head contains a model')
            if len(chosen):
                x, y, kind = head_values(chosen, head)
                finite = np.isfinite(x).all() and np.isfinite(y).all()
                expected_reason = 'cold_train' if finite else 'nonfinite_selected_train'
                if record.reason != expected_reason or (finite and len(chosen) >= MIN_TRAIN):
                    raise ValueError('Saved no-fit head discarded a valid supported pool')
            continue
        if len(chosen) < MIN_TRAIN or hashlib.sha256(encoded.encode()).hexdigest() != record.model_sha256:
            raise ValueError('Saved valid head support/hash mismatch')
        x, y, kind = head_values(chosen, head)
        bins, ticks = bin_features(x, kind), target_ticks(y, 1e-6 if head == 'duration' else 1e-8)
        train = journal[(journal.year == year)&(journal['head'] == head)].sort_values('selected_order')
        if train.sample_id.tolist() != chosen.sample_id.tolist() or train.target_ticks.tolist() != [str(t) for t in ticks]:
            raise ValueError('Saved training target/order mismatch')
        for i in range(bins.shape[1]):
            if (not np.array_equal(train[f'x{i}'].to_numpy(float), x[:, i])
                    or not np.array_equal(train[f'b{i}'].to_numpy(int), bins[:, i])):
                raise ValueError('Saved training feature/bin differs from closed source pool')
        check_model(model, bins, ticks)
        result[(year, head)] = model
    return result


def verify_predictions(tables, models, name, ablation=False):
    for row in tables['model_predictions'].to_dict('records'):
        year, role = int(row['year']), row['role']
        if role == 'continuation':
            features = json.loads(row['features'])
            value = predict_integer(models[(year, 'continuation')], bin_features([features], 'CONT'))[0]
            if str(value) != row['score_ticks']:
                raise ValueError('Saved CONT prediction differs from entry-year model')
        elif row.get('reason') not in ('undefined_or_nofit', 'known_rate_missing'):
            # Entry inputs are independently saved in opportunities; only pure prediction here.
            pool = tables['opportunities']
            selected_row = pool[(pool.ticker == row['ticker'])&(pd.to_datetime(pool.signal_time) == pd.Timestamp(row['clock']))]
            if len(selected_row) != 1:
                raise ValueError('Prediction has no unique saved noon opportunity')
            item = selected_row.iloc[0]
            base = [float(item[f'x{i}']) for i in range(8)]
            for head in (('nominal', 'duration') if name.endswith('-2') else (row['head'],)):
                features = base+[float(row['a']), .001/float(row['a'])] if head == 'scaled' else base
                kind = 'M1' if head == 'scaled' else 'BASE'
                value = predict_integer(models[(year, head)], bin_features([features], kind))[0]
                key = head+'_ticks' if name.endswith('-2') else 'score_ticks'
                if str(value) != row[key]:
                    raise ValueError('Saved fresh head prediction differs from frozen model')
            verify_fresh_action(tables, row, item, name, ablation)


def verify_fresh_action(tables, row, opportunity, name, ablation=False):
    margin = int(opportunity.parameter)
    if name.endswith('-1'):
        value = int(row['score_ticks'])
        if row['head'] == 'scaled':
            a = float(np.float64(opportunity.A)/np.float64(opportunity.C))
            p, q = a.as_integer_ratio()
            expected = value*p > margin*q
            if row['numerator'] != str(p) or row['denominator'] != str(q):
                raise ValueError('Saved RETURN predicate ratio changed')
        else:
            expected = value > margin
    elif name.endswith('-2'):
        date = pd.Timestamp(row['clock']).normalize()-pd.Timedelta(days=1)
        rate = tables['rate'].set_index('date').rate.get(date, np.nan)
        if not np.isfinite(rate) or abs(float(row['r_known'])-float(rate)) > 1e-15:
            raise ValueError('Saved r_known is not previous calendar-date rate')
        rb = int(row['r_bps'])
        expected_bps = 0 if ablation else int(round(float(np.float64(10000.)*np.float64(rate))))
        if rb != expected_bps:
            raise ValueError('Saved rate-bps conversion changed')
        lhs = 36500*int(row['nominal_ticks'])-rb*max(0, int(row['duration_ticks']))
        if str(lhs) != row['score_lhs']:
            raise ValueError('Saved dimensional capital-price predicate changed')
        expected = lhs > 36500*margin
    else:
        expected = int(row['score_ticks']) > 150000
    if bool(row['selected']) != bool(expected):
        raise ValueError('Saved fresh selection differs from exact entry predicate')
