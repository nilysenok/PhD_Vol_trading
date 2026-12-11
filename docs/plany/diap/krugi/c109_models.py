"""C109 exact weighted integer boosting. No markets, fits outside caller input."""
import hashlib
import math
import numpy as np
from c107_models import bin_features, validated_bins, target_ticks
from c109_spec import STAGES, MIN_LEAF


def exact_vector(values, *, positive=False):
    if not all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in values):
        raise TypeError('Expected exact integer vector, not coerced floats/bools')
    result = np.asarray([int(x) for x in values], dtype=object)
    if positive and any(x <= 0 for x in result):
        raise ValueError('Every weight must be strictly positive')
    return result


def integer(value):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise TypeError('Expected exact integer model field')
    return int(value)


def round_even_ratio(numerator, denominator):
    numerator, denominator = exact_vector([numerator, denominator])
    if denominator <= 0:
        raise ValueError('Positive denominator required')
    q, r = divmod(abs(numerator), denominator)
    if 2*r > denominator or (2*r == denominator and q % 2):
        q += 1
    return -q if numerator < 0 else q


def histogram(bins, residuals, weights, rows, feature):
    chosen = bins[rows, feature]
    counts = np.bincount(chosen, minlength=8).tolist()
    w, r = weights[rows], residuals[rows]
    limit = max((abs(int(x))*int(y) for x, y in zip(r, w)), default=0)
    if limit*len(rows) <= 2**62 and max(w, default=0)*len(rows) <= 2**62:
        mass, sums = np.zeros(8, np.int64), np.zeros(8, np.int64)
        ww = np.asarray(w, np.int64)
        np.add.at(mass, chosen, ww)
        np.add.at(sums, chosen, np.asarray(r, np.int64)*ww)
        return counts, mass.tolist(), sums.tolist()
    mass, sums = [0]*8, [0]*8
    for b, value, weight in zip(chosen, r, w):
        mass[int(b)] += int(weight)
        sums[int(b)] += int(value)*int(weight)
    return counts, mass, sums


def best_split(bins, residuals, weights, rows, total, mass, min_leaf):
    count, best = len(rows), None
    for feature in range(8):
        counts, masses, sums = histogram(bins, residuals, weights, rows, feature)
        nl, wl, sl = 0, 0, 0
        for boundary in range(7):
            nl, wl, sl = nl+counts[boundary], wl+masses[boundary], sl+sums[boundary]
            nr, wr, sr = count-nl, mass-wl, total-sl
            if min(nl, nr) < min_leaf:
                continue
            numerator, denominator = sl*sl*wr+sr*sr*wl, wl*wr
            if numerator*mass <= total*total*denominator:
                continue
            if best is None or numerator*best[3] > best[2]*denominator:
                best = (feature, boundary, numerator, denominator)
    return best


def build_node(bins, residuals, weights, rows, depth, min_leaf, stage, path, trace, groups):
    count = len(rows)
    mass = sum(int(weights[i]) for i in rows)
    total = sum(int(residuals[i])*int(weights[i]) for i in rows)
    evidence = dict(stage=stage, path=path, count=count, weight_sum=mass, residual_sum=total,
        membership_sha256=hashlib.sha256(np.asarray(rows, dtype='<i4').tobytes()).hexdigest())
    split = None if depth >= 2 else best_split(bins, residuals, weights, rows, total, mass, min_leaf)
    if split is None:
        value = round_even_ratio(total, 4*mass)
        groups.append((rows, value))
        trace.append(dict(evidence, leaf=value))
        return dict(leaf=value)
    feature, boundary, numerator, denominator = split
    divisor = math.gcd(numerator, denominator)
    trace.append(dict(evidence, feature=feature, boundary=boundary,
        gain_numerator=numerator//divisor, gain_denominator=denominator//divisor))
    mask = bins[rows, feature] <= boundary
    left = build_node(bins, residuals, weights, rows[mask], depth+1, min_leaf, stage, path+'L', trace, groups)
    right = build_node(bins, residuals, weights, rows[~mask], depth+1, min_leaf, stage, path+'R', trace, groups)
    return dict(feature=feature, boundary=boundary, left=left, right=right)


def fit_integer(X_bins, targets, *, weights=None, stages=STAGES, min_leaf=MIN_LEAF):
    bins = validated_bins(X_bins)
    target = exact_vector(targets)
    weight = exact_vector([1]*len(target) if weights is None else weights, positive=True)
    if not len(bins) or len(target) != len(bins) or len(weight) != len(bins):
        raise ValueError('Nonempty aligned targets/weights required')
    stages, min_leaf = exact_vector([stages, min_leaf], positive=True)
    mass = sum(weight)
    f0 = round_even_ratio(sum(x*w for x, w in zip(target, weight)), mass)
    prediction = np.full(len(target), f0, dtype=object)
    rows = np.arange(len(target), dtype=np.int32)
    trees, trace = [], []
    for stage in range(stages):
        residuals = target-prediction
        groups, current = [], []
        trees.append(build_node(bins, residuals, weight, rows, 0, min_leaf, stage, '', current, groups))
        trace.extend(sorted(current, key=lambda x: (len(x['path']), x['path'])))
        for members, value in groups:
            prediction[members] += value
    return dict(kind='weighted_tree', f0=f0, trees=trees, n=len(target), weight_sum=mass,
        stages=stages, min_leaf=min_leaf, trace=trace, train_predictions=[int(x) for x in prediction])


def predict_integer(model, X_bins):
    bins, result = validated_bins(X_bins), []
    for row in bins:
        value = integer(model['f0'])
        for tree in model['trees']:
            node = tree
            while 'leaf' not in node:
                feature, boundary = integer(node['feature']), integer(node['boundary'])
                if not 0 <= feature < 8 or not 0 <= boundary < 7:
                    raise ValueError('Invalid tree split field')
                node = node['left'] if row[feature] <= boundary else node['right']
            value += integer(node['leaf'])
        result.append(value)
    return result
