"""Saved C109 chosen-node/moment arithmetic; no fitting or split search."""
import hashlib
import math
import numpy as np
from c107_saved_models import decimal
from c109_models import integer, round_even_ratio
from c109_ridge import decode


def checked_node(node, rows, bins, residual, weights, depth, stage, path, traces, seen, leaves):
    key = (stage, path)
    if key not in traces or key in seen:
        raise ValueError('Missing/duplicate weighted node membership')
    seen.add(key)
    trace = traces[key]
    count, mass = len(rows), sum(int(weights[i]) for i in rows)
    total = sum(int(residual[i])*int(weights[i]) for i in rows)
    digest = hashlib.sha256(np.asarray(rows, dtype='<i4').tobytes()).hexdigest()
    if (decimal(trace['count']) != count or decimal(trace['weight_sum']) != mass
            or decimal(trace['residual_sum']) != total or trace['membership_sha256'] != digest):
        raise ValueError('Weighted raw count/mass/residual/membership differs')
    if set(node) == {'leaf'}:
        value = integer(node['leaf'])
        if value != round_even_ratio(total, 4*mass) or decimal(trace['leaf']) != value:
            raise ValueError('Weighted leaf violates exact quarter mean')
        leaves.append((rows, value))
        return
    if set(node) != {'feature', 'boundary', 'left', 'right'} or depth >= 2:
        raise ValueError('Invalid depth2 node shape')
    feature, boundary = integer(node['feature']), integer(node['boundary'])
    if not 0 <= feature < 8 or not 0 <= boundary < 7:
        raise ValueError('Invalid weighted split coordinate')
    if integer(trace['feature']) != feature or integer(trace['boundary']) != boundary:
        raise ValueError('Node and flat split trace differ')
    mask = bins[rows, feature] <= boundary
    left, right = rows[mask], rows[~mask]
    if min(len(left), len(right)) < 100:
        raise ValueError('Weighted split fakes actual-row minleaf100')
    wl, wr = sum(int(weights[i]) for i in left), sum(int(weights[i]) for i in right)
    sl, sr = sum(int(residual[i])*int(weights[i]) for i in left), sum(int(residual[i])*int(weights[i]) for i in right)
    numerator, denominator = sl*sl*wr+sr*sr*wl, wl*wr
    divisor = math.gcd(numerator, denominator)
    if (numerator*mass <= total*total*denominator or decimal(trace['gain_numerator']) != numerator//divisor
            or decimal(trace['gain_denominator']) != denominator//divisor):
        raise ValueError('Saved weighted chosen gain is wrong/nonpositive')
    checked_node(node['left'], left, bins, residual, weights, depth+1, stage, path+'L', traces, seen, leaves)
    checked_node(node['right'], right, bins, residual, weights, depth+1, stage, path+'R', traces, seen, leaves)


def verify_tree(model, bins, targets, weights, flat):
    if (integer(model['n']) != len(bins) or integer(model['stages']) != 32
            or integer(model['min_leaf']) != 100 or len(model['trees']) != 32
            or integer(model['weight_sum']) != sum(weights)):
        raise ValueError('Wrong weighted production cardinality/constants')
    f0 = integer(model['f0'])
    if f0 != round_even_ratio(sum(t*w for t, w in zip(targets, weights)), sum(weights)):
        raise ValueError('Weighted F0 differs from selected target mean')
    traces = {(integer(x['stage']), str(x['path'])): x for x in model['trace']}
    stored = {(integer(x.stage), str(x.path)): x for x in flat.itertuples(index=False)}
    if len(traces) != len(model['trace']) or len(stored) != len(flat) or set(stored) != set(traces):
        raise ValueError('Weighted model/flat node inventory differs')
    for key, node in traces.items():
        row = stored[key]
        for field, value in node.items():
            actual = getattr(row, field)
            if field in ('path', 'membership_sha256'):
                if actual != value:
                    raise ValueError('Node trace string differs')
            elif decimal(actual) != integer(value):
                raise ValueError('Node trace integer differs')
    prediction = np.full(len(bins), f0, dtype=object)
    target, weight = np.asarray(targets, dtype=object), np.asarray(weights, dtype=object)
    rows, seen = np.arange(len(bins), dtype=np.int32), set()
    for stage, tree in enumerate(model['trees']):
        leaves = []
        checked_node(tree, rows, bins, target-prediction, weight, 0, stage, '', traces, seen, leaves)
        for members, value in leaves:
            prediction[members] += value
    if seen != set(traces) or [integer(x) for x in model['train_predictions']] != [int(x) for x in prediction]:
        raise ValueError('Weighted training prediction/trace coverage differs')


def verify_ridge(model, bins, targets, moments):
    if integer(model['n']) != len(bins) or integer(model['lam']) != 4:
        raise ValueError('Wrong ridge cardinality/fixed penalty')
    if len(model['matrix']) != 9 or any(len(row) != 9 for row in model['matrix']) or len(model['rhs']) != 9:
        raise ValueError('Ridge sufficient-statistic dimensions differ')
    vector = np.column_stack([np.ones(len(bins), dtype=np.int64), 2*bins.astype(np.int64)-7])
    matrix = (vector.T@vector).tolist()
    for j in range(1, 9):
        matrix[j][j] += 4*len(bins)
    rhs = [sum(int(v)*int(t) for v, t in zip(vector[:, j], targets)) for j in range(9)]
    if (any(integer(x) != y for a, b in zip(model['matrix'], matrix) for x, y in zip(a, b))
            or [integer(x) for x in model['rhs']] != rhs):
        raise ValueError('Ridge selected sufficient statistics differ')
    from c104_artifacts import canonical
    if len(moments) != 1:
        raise ValueError('Ridge moment row missing/duplicated')
    row = moments.iloc[0]
    for key, value in (('matrix_json', matrix), ('rhs_json', rhs), ('coefficients_json', model['coefficients'])):
        if row[key] != canonical(value):
            raise ValueError('Ridge published moment journal differs')
    coefficients = [decode(x) for x in model['coefficients']]
    if len(coefficients) != 9 or any(sum(matrix[i][j]*coefficients[j] for j in range(9)) != rhs[i] for i in range(9)):
        raise ValueError('Saved ridge coefficients violate the unique normal-equation solution')
    predictions = [round_even_ratio(x.numerator, x.denominator) for x in
        (sum(int(v)*c for v, c in zip(row, coefficients)) for row in vector)]
    if [integer(x) for x in model['train_predictions']] != predictions:
        raise ValueError('Ridge saved training traversal differs')
    verify_ldl(model, matrix)


def verify_ldl(model, matrix):
    if 'lower' not in model and 'diagonal' not in model:
        return
    lower = [[decode(x) for x in row] for row in model['lower']]
    diagonal = [decode(x) for x in model['diagonal']]
    if len(lower) != 9 or any(len(row) != 9 for row in lower) or len(diagonal) != 9:
        raise ValueError('Ridge factor trace dimensions differ')
    if any(x <= 0 for x in diagonal):
        raise ValueError('Ridge factor trace has nonpositive pivot')
    if any(lower[i][j] != int(i == j) for i in range(9) for j in range(i, 9)):
        raise ValueError('Ridge L trace is not unit lower triangular')
    if any(sum(lower[i][k]*diagonal[k]*lower[j][k] for k in range(9)) != matrix[i][j]
           for i in range(9) for j in range(9)):
        raise ValueError('Ridge LDL trace does not factor its selected normal matrix')
