"""Independent interval fit; callable only with explicit synthetic records in M1."""
from fractions import Fraction as F
import math
from mpmath import iv
from exact import rational
from intervals import interval, endpoints, round64, encode, NumericalStop, PRECISIONS
from state import g


def moments(errors):
    errors = list(map(rational, errors[-22:]))
    n = len(errors)
    if n == 0:
        return F(0), F(0), F(0), F(0)
    mean = sum(errors, F(0)) / n
    variance = sum(((v - mean) ** 2 for v in errors), F(0)) / n
    return g(mean), g(variance), g(abs(errors[-1])), F(n, 22)


def tokens(record):
    b, x = rational(record['B']), rational(record['X'])
    return [F(1), ('log', b), ('log', x / b)] + list(moments(record['errors']))


def values(record):
    result = []
    for value in tokens(record):
        if isinstance(value, tuple):
            v = iv.log(interval(value[1]))
            result.append(v / (1 + abs(v)))
        else:
            result.append(interval(value))
    return result


def eligible(record, cut):
    return (math.isfinite(float(record['Y'])) and record['Y'] >= 0
            and record['v'] < cut and record['received'] <= cut
            and record['block_cut'] <= record['s'] < record['block_stop']
            and record['block_cut'] <= record['v'] < record['block_stop'])


def cholesky_solve(matrix, target):
    n = len(target)
    lower = [[iv.mpf(0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            r = matrix[i][j] - sum((lower[i][k] * lower[j][k] for k in range(j)), iv.mpf(0))
            if i == j:
                if endpoints(r)[0] <= 0:
                    raise NumericalStop('positive Cholesky pivot not certified')
                lower[i][j] = iv.sqrt(r)
            else:
                lower[i][j] = r / lower[j][j]
    y = []
    for i in range(n):
        y.append((target[i] - sum((lower[i][j] * y[j] for j in range(i)), iv.mpf(0))) / lower[i][i])
    x = [iv.mpf(0) for _ in range(n)]
    for i in reversed(range(n)):
        x[i] = (y[i] - sum((lower[j][i] * x[j] for j in range(i + 1, n)), iv.mpf(0))) / lower[i][i]
    for i in range(n):
        terms = [matrix[i][j] * x[j] for j in range(n)]
        residual = sum(terms, iv.mpf(0)) - target[i]
        den = abs(target[i]) + sum((abs(t) for t in terms), iv.mpf(0))
        lower_den = max(F(1), endpoints(den)[0])
        if endpoints(abs(residual))[1] / lower_den > F(1, 10 ** 12):
            raise NumericalStop('equation residual not certified')
    return x


def coarse(records, query, cut):
    train = [r for r in records if eligible(r, cut)]
    if len({r['target_idx'] for r in train}) < 22:
        return {'mu_saved': float(query['B']), 'cold': True, 'n': len(train), 'dps': 0}
    q = [rational(r['Y']) / rational(r['B']) for r in train]
    assert min(q) >= 0
    meanq = sum(q, F(0)) / len(q)
    structural = [len({tokens(r)[j] for r in train}) == 1 for j in range(7)]
    refinements = []
    for precision in PRECISIONS:
        iv.dps = precision
        try:
            raw = [values(r) for r in train]
            centers = [sum((r[j] for r in raw), iv.mpf(0)) / len(raw) for j in range(7)]
            centered = [[iv.mpf(0) if structural[j] else r[j] - centers[j] for j in range(7)] for r in raw]
            matrix = [[iv.mpf(22 * int(i == j)) + sum((r[i] * r[j] for r in centered), iv.mpf(0)) for j in range(7)] for i in range(7)]
            rhs = [sum((r[j] * interval(y - meanq) for r, y in zip(centered, q)), iv.mpf(0)) for j in range(7)]
            if all(y == meanq for y in q):
                beta = [iv.mpf(0)] * 7
            else:
                beta = cholesky_solve(matrix, rhs)
            phi = values(query)
            prediction = interval(meanq) + sum(((phi[j] - centers[j]) * beta[j] for j in range(7)), iv.mpf(0))
            lo, hi = endpoints(prediction)
            if hi <= 0:
                positive = iv.mpf(0)
            elif lo >= 0:
                positive = prediction
            else:
                positive = iv.mpf([0, 1]) * interval(hi)
            mu = interval(rational(query['B'])) * positive
            saved = round64(mu)
            return {'mu_saved': saved, 'mu_interval': encode(mu), 'cold': False,
                    'n': len(train), 'dps': precision, 'beta': [encode(v) for v in beta],
                    'structural_constants': structural, 'refinements': refinements}
        except NumericalStop as exc:
            refinements.append({'dps': precision, 'reason': str(exc)})
    raise NumericalStop(str(refinements))


def loading(records, key):
    assert len({r['target_idx'] for r in records}) >= 22
    t = [rational(r[key]) for r in records]
    y = [rational(r['Y']) - rational(r['mu_old']) for r in records]
    tm, ym = sum(t, F(0)) / len(t), sum(y, F(0)) / len(y)
    beta = sum(((a - tm) * (b - ym) for a, b in zip(t, y)), F(0))
    beta /= 22 + sum(((a - tm) ** 2 for a in t), F(0))
    return tm, beta
