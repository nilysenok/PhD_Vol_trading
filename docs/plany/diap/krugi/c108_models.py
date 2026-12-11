"""Pure deterministic integer residual boosting; no sklearn or market reads."""
import hashlib
import math
import numpy as np
from c108_spec import DELTA, EDGES, M1_EDGES, CONT_EDGES, STAGES, MIN_LEAF


def round_even_ratio(numerator, denominator):
    if not isinstance(numerator, (int, np.integer)) or not isinstance(denominator, (int, np.integer)):
        raise TypeError('Exact rational rounding requires integers')
    if denominator <= 0:
        raise ValueError('Positive denominator required')
    value, count = int(numerator), int(denominator)
    quotient, remainder = divmod(abs(value), count)
    if 2*remainder > count or (2*remainder == count and quotient % 2):
        quotient += 1
    return -quotient if value < 0 else quotient


def target_ticks(values, delta=DELTA):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError('Selected unit-excess targets must be finite vector')
    with np.errstate(over='ignore', invalid='ignore'):
        divided = array/np.float64(delta)
    if not np.isfinite(divided).all():
        raise ValueError('Target fixed-point conversion overflow')
    return [int(round(float(x))) for x in divided]


def bin_features(features, kind='BASE'):
    edges_by_kind = dict(BASE=EDGES, M1=M1_EDGES, CONT=CONT_EDGES)
    if kind not in edges_by_kind:
        raise ValueError('Unregistered C108 feature family')
    selected_edges = edges_by_kind[kind]
    array = np.asarray(features, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(selected_edges) or not np.isfinite(array).all():
        raise ValueError('Defined scoring features must be finite (N,8)')
    result = np.empty(array.shape, dtype=np.uint8)
    for f, edges in enumerate(selected_edges):
        result[:, f] = np.searchsorted(edges, array[:, f], side='left')
    return result


def validated_bins(values):
    array = np.asarray(values)
    if (array.ndim != 2 or array.shape[1] not in (8, 10, 12) or array.dtype.kind not in 'iu'
            or (array < 0).any() or (array > 7).any()):
        raise ValueError('Expected integer feature bins (N,8) in0..7')
    if len(array) >= 2**31:
        raise ValueError('Membership index exceeds declared int32 trace schema')
    return array.astype(np.uint8, copy=False)


def histogram(bins, residuals, rows, feature):
    chosen = bins[rows, feature]
    counts = np.bincount(chosen, minlength=8).tolist()
    values = residuals[rows]
    limit = max((abs(int(x)) for x in values), default=0)
    if limit*len(values) <= 2**62:
        sums = np.zeros(8, dtype=np.int64)
        np.add.at(sums, chosen, np.asarray(values, dtype=np.int64))
        return counts, [int(x) for x in sums]
    sums = [0]*8
    for b, value in zip(chosen, values):
        sums[int(b)] += int(value)
    return counts, sums


def best_split(bins, residuals, rows, total, min_leaf):
    count = len(rows)
    best = None
    for feature in range(bins.shape[1]):
        counts, sums = histogram(bins, residuals, rows, feature)
        nl, sl = 0, 0
        for boundary in range(7):
            nl, sl = nl+counts[boundary], sl+sums[boundary]
            nr, sr = count-nl, total-sl
            if min(nl, nr) < min_leaf:
                continue
            numerator, denominator = sl*sl*nr+sr*sr*nl, nl*nr
            if numerator*count <= total*total*denominator:
                continue
            if best is None or numerator*best[3] > best[2]*denominator:
                best = (feature, boundary, numerator, denominator)
    return best


def build_node(bins, residuals, rows, depth, min_leaf, stage, path, trace, groups):
    count, total = len(rows), sum(int(residuals[i]) for i in rows)
    evidence = dict(stage=stage, path=path, count=count, residual_sum=total,
        membership_sha256=hashlib.sha256(np.asarray(rows, dtype='<i4').tobytes()).hexdigest())
    split = None if depth >= 2 else best_split(bins, residuals, rows, total, min_leaf)
    if split is None:
        value = round_even_ratio(total, 4*count)
        groups.append((rows, value))
        trace.append(dict(evidence, leaf=value))
        return dict(leaf=value)
    feature, boundary, numerator, denominator = split
    gcd = math.gcd(numerator, denominator)
    trace.append(dict(evidence, feature=feature, boundary=boundary,
                      gain_numerator=numerator//gcd, gain_denominator=denominator//gcd))
    mask = bins[rows, feature] <= boundary
    left = build_node(bins, residuals, rows[mask], depth+1, min_leaf, stage, path+'L', trace, groups)
    right = build_node(bins, residuals, rows[~mask], depth+1, min_leaf, stage, path+'R', trace, groups)
    return dict(feature=feature, boundary=boundary, left=left, right=right)


def fit_integer(X_bins, targets, *, stages=STAGES, min_leaf=MIN_LEAF):
    bins = validated_bins(X_bins)
    if len(targets) != len(bins) or not len(bins) or stages < 1 or min_leaf < 1:
        raise ValueError('Nonempty aligned targets and positive fit parameters required')
    if not all(isinstance(x, (int, np.integer)) for x in targets):
        raise TypeError('Targets must already be exact integer ticks')
    target = np.asarray([int(x) for x in targets], dtype=object)
    f0 = round_even_ratio(sum(target), len(target))
    prediction = np.full(len(target), f0, dtype=object)
    rows = np.arange(len(target), dtype=np.int32)
    trees, trace = [], []
    for stage in range(int(stages)):
        residuals = target-prediction
        groups, current = [], []
        tree = build_node(bins, residuals, rows, 0, int(min_leaf), stage, '', current, groups)
        trees.append(tree)
        trace.extend(sorted(current, key=lambda x: (len(x['path']), x['path'])))
        for members, value in groups:
            prediction[members] += value
    return dict(f0=f0, trees=trees, n=len(target), stages=int(stages), min_leaf=int(min_leaf), features=bins.shape[1],
                trace=trace, train_predictions=[int(x) for x in prediction])


def predict_integer(model, X_bins):
    bins = validated_bins(X_bins)
    if bins.shape[1] != model.get('features', bins.shape[1]):
        raise ValueError('Model/input feature width mismatch')
    result = []
    for row in bins:
        value = int(model['f0'])
        for tree in model['trees']:
            node = tree
            while 'leaf' not in node:
                node = node['left'] if row[node['feature']] <= node['boundary'] else node['right']
            value += int(node['leaf'])
        result.append(value)
    return result

