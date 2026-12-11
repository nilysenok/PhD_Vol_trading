"""C110 four-feature exact integer boosting, independent of sklearn."""
import hashlib
import math
import numpy as np
from c110_numeric import integer, round_ratio, validated_bins
from c110_spec import STAGES, MIN_LEAF


def histogram(bins, residuals, rows, feature):
    counts = [0]*8
    sums = [0]*8
    for i in rows:
        b = int(bins[i, feature])
        counts[b] += 1
        sums[b] += integer(residuals[i])
    return counts, sums


def best_split(bins, residuals, rows, total, minimum):
    n, best = len(rows), None
    for feature in range(4):
        counts, sums = histogram(bins, residuals, rows, feature)
        nl = sl = 0
        for boundary in range(7):
            nl, sl = nl+counts[boundary], sl+sums[boundary]
            nr, sr = n-nl, total-sl
            if min(nl, nr) < minimum:
                continue
            numerator, denominator = sl*sl*nr+sr*sr*nl, nl*nr
            if numerator*n <= total*total*denominator:
                continue
            if best is None or numerator*best[3] > best[2]*denominator:
                best = (feature, boundary, numerator, denominator)
    return best


def node(bins, residuals, rows, depth, minimum, stage, path, trace, groups):
    total = sum(integer(residuals[i]) for i in rows)
    evidence = dict(stage=stage, path=path, count=len(rows), residual_sum=total,
        membership_sha256=hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest())
    split = None if depth == 2 else best_split(bins, residuals, rows, total, minimum)
    if split is None:
        value = round_ratio(total, 4*len(rows))
        trace.append(dict(evidence, leaf=value))
        groups.append((rows, value))
        return dict(leaf=value)
    feature, boundary, numerator, denominator = split
    common = math.gcd(numerator, denominator)
    trace.append(dict(evidence, feature=feature, boundary=boundary,
                      gain_numerator=numerator//common, gain_denominator=denominator//common))
    mask = bins[rows, feature] <= boundary
    left = node(bins, residuals, rows[mask], depth+1, minimum, stage, path+'L', trace, groups)
    right = node(bins, residuals, rows[~mask], depth+1, minimum, stage, path+'R', trace, groups)
    return dict(feature=feature, boundary=boundary, left=left, right=right)


def fit_integer(features, targets, *, stages=STAGES, min_leaf=MIN_LEAF):
    bins = validated_bins(features)
    targets = [integer(value) for value in targets]
    if not len(bins) or len(bins) != len(targets):
        raise ValueError('Nonempty aligned exact targets required')
    if integer(stages) != STAGES or integer(min_leaf) != MIN_LEAF:
        raise ValueError('C110 tree constants cannot be weakened')
    f0 = round_ratio(sum(targets), len(targets))
    prediction = np.full(len(targets), f0, dtype=object)
    target = np.asarray(targets, dtype=object)
    rows = np.arange(len(target), dtype=np.int64)
    trees, trace = [], []
    for stage in range(STAGES):
        residuals = target-prediction
        groups, current = [], []
        trees.append(node(bins, residuals, rows, 0, MIN_LEAF, stage, '', current, groups))
        trace.extend(sorted(current, key=lambda x: (len(x['path']), x['path'])))
        for members, value in groups:
            prediction[members] += value
    return dict(f0=f0, trees=trees, trace=trace, n=len(targets), stages=STAGES,
                min_leaf=MIN_LEAF, train_predictions=[integer(x) for x in prediction])


def predict_integer(model, features):
    result = []
    for row in validated_bins(features):
        value = integer(model['f0'])
        for tree in model['trees']:
            current = tree
            while 'leaf' not in current:
                current = current['left'] if row[current['feature']] <= current['boundary'] else current['right']
            value += integer(current['leaf'])
        result.append(value)
    return result
