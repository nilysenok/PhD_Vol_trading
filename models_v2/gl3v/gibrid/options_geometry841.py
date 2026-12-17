"""Target-free source transforms, exact support/quantiles and common geometry."""
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import math
import numpy as np
from .options_basis841 import basis, roughness, level_block


def quote_coordinates(vix, vix3m):
    if any(not isinstance(v, Decimal) or not v.is_finite() or v <= 0 for v in (vix, vix3m)):
        raise ValueError('841_POSITIVE_DECIMAL_PAIR')
    ratio = Fraction(vix3m)/Fraction(vix)
    with localcontext(Context(prec=40, rounding=ROUND_HALF_EVEN)):
        first, second = vix.ln(), vix3m.ln()
        logs = np.array([float(first), float(second-first)])
    if not np.isfinite(logs).all():
        raise ArithmeticError('841_LOG_PROJECTION')
    return logs, str(ratio.numerator)+'/'+str(ratio.denominator)


def calendar(origins, observations):
    s, d = (np.asarray(z, dtype='datetime64[D]') for z in (origins, observations))
    if s.ndim != 1 or d.shape != s.shape or np.isnat(s).any() or np.isnat(d).any():
        raise ValueError('841_CALENDAR_SCHEMA')
    age = (s-d).astype(int)-2
    if ((age < 0) | (age > 21)).any():
        raise ValueError('841_SOURCE_WINDOW_CLOCK')
    elapsed = (s-np.datetime64('2014-01-01')).astype(int)
    angle = 2*np.pi*elapsed/365.25
    return np.column_stack((age/21., elapsed/(5*365.25), np.sin(angle), np.cos(angle)))


def exact_left_knots(x, rational_weights):
    if len(x) != len(rational_weights) or not len(x) or not np.isfinite(x).all():
        raise ValueError('841_QUANTILE_SCHEMA')
    if any(not isinstance(w, Fraction) or w <= 0 for w in rational_weights):
        raise ValueError('841_EXACT_POSITIVE_WEIGHTS_REQUIRED')
    order = np.argsort(x, kind='stable')
    total = sum(rational_weights, Fraction())
    inner = []
    for j in (1, 2):
        target, running = total*Fraction(j, 3), Fraction()
        for index in order:
            running += rational_weights[index]
            if running >= target:
                inner.append(x[index]); break
    return np.array([min(x), *inner, max(x)])


def prefix(origins, index, coordinates, c, take, counts):
    s, i = np.asarray(origins), np.asarray(index, int)
    take = np.asarray(take, int)
    if not len(take) or coordinates.shape != (len(i), 2) or c.shape != (len(i), 4):
        raise ValueError('841_PREFIX_SCHEMA')
    ss = np.unique(s[take]); days = len(ss)
    weights = [Fraction(days, 17*int(counts[i[t]])) for t in take]
    row_weight = np.array([float(w) for w in weights])
    source, common_c, origin_weights = [], [], []
    for day in ss:
        at = np.flatnonzero(s[take] == day); positions = take[at]
        if len(set(i[positions])) != len(positions): raise ValueError('841_DUPLICATE_ORIGIN_NAME')
        np.testing.assert_array_equal(coordinates[positions], np.broadcast_to(coordinates[positions[0]], (len(at), 2)))
        np.testing.assert_array_equal(c[positions], np.broadcast_to(c[positions[0]], (len(at), 4)))
        source.append(coordinates[positions[0]]); common_c.append(c[positions[0]])
        origin_weights.append(sum((weights[k] for k in at), Fraction()))
    source, common_c = np.asarray(source), np.asarray(common_c)
    total = sum(origin_weights, Fraction())
    prob = np.array([float(w/total) for w in origin_weights])
    mean = lambda a: np.array([math.fsum(prob*a[:, j]) for j in range(a.shape[1])])
    logs_mean, c_mean = mean(source), mean(common_c)
    x = source[:, 0]-logs_mean[0]
    knots = exact_left_knots(x, origin_weights)
    out = dict(origins=ss, origin_weight_num=np.array([str(w.numerator) for w in origin_weights]),
        origin_weight_den=np.array([str(w.denominator) for w in origin_weights]),
        take=take, weights=row_weight, weight_num=np.array([str(w.numerator) for w in weights]),
        weight_den=np.array([str(w.denominator) for w in weights]), D=np.array(days), means=logs_mean, c_mean=c_mean,
        knots=knots, knots_valid=np.array((np.diff(knots) > 0).all()))
    if not bool(out['knots_valid']): return out
    bb = basis(x, knots)
    out['basis_mean'] = mean(bb)
    ff = np.column_stack((np.ones(len(ss)), common_c-c_mean))
    out['G'] = np.empty((5, 5))
    for j in range(5):
        for k in range(j, 5):
            out['G'][j, k] = out['G'][k, j] = math.fsum(prob*ff[:, j]*ff[:, k])
    out['JB'] = roughness(knots)
    out['M'] = np.eye(15)+np.kron(out['G'], out['JB'])
    if not np.isfinite(out['M']).all(): raise ArithmeticError('841_DENSE_PENALTY_NONFINITE')
    return out


def transform(g, coordinates, c):
    x, u = coordinates[:, 0]-g['means'][0], coordinates[:, 1]-g['means'][1]
    cc = c-g['c_mean']
    if not bool(g['knots_valid']): return cc, np.empty((len(x), 0)), u
    bb = basis(x, g['knots'])-g['basis_mean']
    return cc, level_block(cc, bb), u
