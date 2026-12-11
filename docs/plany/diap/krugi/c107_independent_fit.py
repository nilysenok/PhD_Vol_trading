"""Scalar rational C107 oracle; no author model or prepared-bin imports."""
from fractions import Fraction
import hashlib
import math
import numbers
import struct

SIGNED = (-2., -1., -.5, 0., .5, 1., 2.)
EDGES = [SIGNED, SIGNED, SIGNED, (0., .25, .5, 1., 2., 4., 8.),
         (-.75, -.5, -.25, 0., .25, .5, .75), SIGNED, SIGNED, SIGNED]


def round_even_ratio(total, count):
    if any(not isinstance(v, numbers.Integral) or isinstance(v, bool) for v in (total, count)):
        raise TypeError('exact rational integer numerator/denominator required')
    if count <= 0:
        raise ValueError('positive denominator required')
    sign = -1 if total < 0 else 1
    whole, remainder = divmod(abs(int(total)), int(count))
    if 2 * remainder > count or (2 * remainder == count and whole % 2):
        whole += 1
    return sign * whole


def target_ticks(values, binary=False):
    result = []
    for value in values:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('nonfinite target')
        if binary:
            result.append(100000000 if value > 0 else 0)
        else:
            scaled = value / 1e-8
            if not math.isfinite(scaled):
                raise ValueError('target overflow')
            result.append(round(scaled))
    return result


def bin_features(matrix):
    result = []
    for row in matrix:
        if len(row) != 8 or not all(math.isfinite(float(x)) for x in row):
            raise ValueError('undefined feature vector')
        result.append([sum(edge < float(x) for edge in edges)
                       for x, edges in zip(row, EDGES)])
    return result


def _leaf_prediction(node, row):
    while 'leaf' not in node:
        side = 'left' if row[node['feature']] <= node['boundary'] else 'right'
        node = node[side]
    return node['leaf']


def predict_integer(model, matrix):
    return [model['f0'] + sum(_leaf_prediction(tree, row)
                             for tree in model['trees']) for row in matrix]


def _fit(matrix, targets, *, stages=32, min_leaf=100, histogram=False):
    matrix = [tuple(row) for row in matrix]
    if any(not isinstance(x, numbers.Integral) or isinstance(x, bool) for x in targets):
        raise TypeError('exact integer target ticks required')
    targets = [int(x) for x in targets]
    if not targets or len(matrix) != len(targets):
        raise ValueError('empty or mismatched train')
    if min_leaf < 1 or stages < 1:
        raise ValueError('invalid architecture')
    if any(len(row) != 8 or any(not isinstance(v, numbers.Integral) or isinstance(v, bool) or not 0 <= v <= 7 for v in row)
           for row in matrix):
        raise ValueError('invalid bins')
    initial = round_even_ratio(sum(targets), len(targets))
    model = {'f0': initial, 'trees': [], 'n': len(targets),
             'stages': stages, 'min_leaf': min_leaf, 'trace': []}
    fitted = [initial] * len(targets)
    for stage in range(stages):
        residuals = [y - f for y, f in zip(targets, fitted)]

        def grow(indices, depth, path):
            count, total = len(indices), sum(residuals[i] for i in indices)
            best, chosen = Fraction(total * total, count), None
            if depth < 2:
                search = _split_histogram if histogram else _split_scalar
                best, chosen = search(matrix, residuals, indices, min_leaf, best)
            evidence = {'stage': stage, 'path': path, 'count': count,
                        'sum': total, 'residual_sum': total,
                        'membership_sha256': hashlib.sha256(struct.pack('<'+'i'*count, *indices)).hexdigest()}
            if not histogram:
                evidence['membership'] = list(indices)
            model['trace'].append(evidence)
            if chosen is None:
                value = round_even_ratio(total, 4 * count)
                evidence['leaf'] = value
                return {'leaf': value}
            feature, boundary, left, right = chosen
            evidence.update(feature=feature, boundary=boundary,
                            gain_numerator=best.numerator, gain_denominator=best.denominator)
            return {'feature': feature, 'boundary': boundary,
                    'left': grow(left, depth + 1, path + 'L'),
                    'right': grow(right, depth + 1, path + 'R')}

        tree = grow(list(range(len(targets))), 0, '')
        model['trees'].append(tree)
        fitted = [f + _leaf_prediction(tree, row) for f, row in zip(fitted, matrix)]
    model['trace'].sort(key=lambda row: (row['stage'], len(row['path']), row['path']))
    return model


def _split_scalar(matrix, residual, indices, minimum, best):
    chosen = None
    for feature in range(8):
        for boundary in range(7):
            left = [i for i in indices if matrix[i][feature] <= boundary]
            right = [i for i in indices if matrix[i][feature] > boundary]
            if min(len(left), len(right)) < minimum:
                continue
            sl, sr = sum(residual[i] for i in left), sum(residual[i] for i in right)
            value = Fraction(sl*sl, len(left))+Fraction(sr*sr, len(right))
            if value > best:
                best, chosen = value, (feature, boundary, left, right)
    return best, chosen


def _split_histogram(matrix, residual, indices, minimum, best):
    selected = None
    total, n = sum(residual[i] for i in indices), len(indices)
    for feature in range(8):
        counts, sums = [0]*8, [0]*8
        for i in indices:
            b = matrix[i][feature]
            counts[b] += 1
            sums[b] += residual[i]
        left_n = left_sum = 0
        for boundary in range(7):
            left_n += counts[boundary]
            left_sum += sums[boundary]
            right_n, right_sum = n-left_n, total-left_sum
            if min(left_n, right_n) < minimum:
                continue
            value = Fraction(left_sum*left_sum, left_n)+Fraction(right_sum*right_sum, right_n)
            if value > best:
                best, selected = value, (feature, boundary)
    if selected is None:
        return best, None
    feature, boundary = selected
    left = [i for i in indices if matrix[i][feature] <= boundary]
    right = [i for i in indices if matrix[i][feature] > boundary]
    return best, (feature, boundary, left, right)


def fit_integer(matrix, targets, *, stages=32, min_leaf=100):
    return _fit(matrix, targets, stages=stages, min_leaf=min_leaf, histogram=False)


def fit_histogram(matrix, targets, *, stages=32, min_leaf=100):
    return _fit(matrix, targets, stages=stages, min_leaf=min_leaf, histogram=True)
