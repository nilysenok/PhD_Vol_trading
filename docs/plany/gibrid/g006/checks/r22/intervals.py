"""Directed interval guarantees, no history access or author imports."""
from fractions import Fraction as F
import math
from mpmath import iv
from exact import canonical, rational

PRECISIONS = (96, 192, 384, 768)


class NumericalStop(RuntimeError):
    pass


def endpoints(x):
    out = []
    for sign, mantissa, exponent, _bits in x._mpi_:
        if _bits < 0:
            raise NumericalStop('nonfinite interval endpoint')
        if exponent >= 0:
            out.append(F((-1) ** sign * mantissa * 2 ** exponent))
        else:
            out.append(F((-1) ** sign * mantissa, 2 ** (-exponent)))
    return tuple(out)


def interval(value):
    value = rational(value)
    return iv.mpf(value.numerator) / value.denominator


def encode(value):
    return [list(endpoint) for endpoint in value._mpi_]


def round64(value):
    low, high = endpoints(value)
    try:
        first, last = float(low), float(high)
    except OverflowError as exc:
        raise NumericalStop('RN64 overflow') from exc
    if not math.isfinite(first) or first.hex() != last.hex():
        raise NumericalStop('RN64 not certified')
    return first


def log_value(coefficients):
    return sum((interval(c) * iv.log(iv.mpf(p)) for p, c in sorted(coefficients.items())), iv.mpf(0))


def projector(b, x, mu, weights):
    obj = canonical(b, x, mu, weights)
    n = len(b)
    result = [[interval(int(i == j)) for j in range(n)] for i in range(n)]
    for vector, norm in zip(obj['basis'], obj['norms']):
        for i in range(n):
            for j in range(n):
                result[i][j] -= interval(vector[i] * vector[j] * weights[j] / norm)
    norm = iv.mpf(0)
    if not obj['log_zero']:
        r = [log_value(row) for row in obj['residual']]
        norm = sum((interval(w) * v * v for w, v in zip(weights, r)), iv.mpf(0))
        if endpoints(norm)[0] <= 0:
            raise NumericalStop('nonzero log norm not certified')
        for i in range(n):
            for j in range(n):
                result[i][j] -= r[i] * r[j] * interval(weights[j]) / norm
    a = [interval(v) for v in obj['a']]
    logs = [log_value(v) for v in obj['logs']]
    original = [[iv.mpf(1), interval(v - u), ai, li, ai * interval(m) + li]
                for u, v, m, ai, li in zip(b, x, mu, a, logs)]
    # Registered column scaling is represented and certified. Exact span is unchanged.
    scaled = []
    for j in range(5):
        norms = [endpoints(abs(row[j])) for row in original]
        lower = max([F(1)] + [z[0] for z in norms])
        upper = max([F(1)] + [z[1] for z in norms])
        denominator = interval(lower) + iv.mpf([0, 1]) * (interval(upper) - interval(lower))
        scaled.append([row[j] / denominator for row in original])
    return result, original, obj['rank'], norm, scaled


def matvec(matrix, vector):
    return [sum((a * b for a, b in zip(row, vector)), iv.mpf(0)) for row in matrix]


def balances(matrix, vector, weights):
    values, ratios = [], []
    for j in range(5):
        terms = [interval(w) * row[j] * v for row, w, v in zip(matrix, weights, vector)]
        value = sum(terms, iv.mpf(0))
        norm = sum((abs(t) for t in terms), iv.mpf(0))
        lo, hi = endpoints(norm)
        denominator = iv.mpf(1) if hi <= 1 else norm if lo >= 1 else interval(1) + iv.mpf([0, 1]) * (norm - 1)
        ratio = abs(value) / denominator
        if endpoints(ratio)[1] > F(1, 10 ** 12):
            raise NumericalStop('balance tolerance not certified')
        values.append(encode(value))
        ratios.append(encode(ratio))
    return values, ratios


def issue(b_input, x_input, mu_input, z_builder, weights=None, incoming=None, precisions=PRECISIONS):
    b, x, mu = [[rational(v) for v in seq] for seq in [b_input, x_input, mu_input]]
    assert len(b) == len(x) == len(mu) <= 17
    assert all(v > 0 for v in b + x)
    assert all(v >= 0 for v in mu)
    weights = [F(1)] * len(b) if weights is None else list(map(rational, weights))
    assert all(w >= 0 for w in weights)
    active = [i for i in range(len(b)) if b[i] != x[i] and weights[i] > 0]
    if not active:
        return {'pi': None if incoming is not None else [.5] * len(b),
                'pi_N': None if incoming is not None else [.5] * len(b),
                'rank': 0, 'dps': 0, 'active': [], 'empty': True,
                'status': 'NA_EMPTY_POSTHOC' if incoming is not None else 'ZERO_LIVE_DIRECTION'}
    fail = []
    for precision in precisions:
        iv.dps = precision
        try:
            sb, sx, sm, sw = [[seq[i] for i in active] for seq in [b, x, mu, weights]]
            q, a, rank, norm, _scaled = projector(sb, sx, sm, sw)
            z = z_builder(iv)
            assert len(z) == len(b)
            if incoming is None:
                for value in z:
                    assert endpoints(value)[0] >= 0 and endpoints(value)[1] <= 1
                d = [v / (2 * iv.sqrt(17)) for v in matvec(q, [z[i] for i in active])]
            else:
                literal = incoming(iv) if callable(incoming) else [interval(rational(v)) for v in incoming]
                d = matvec(q, [literal[i] for i in active])
                row_norm = [sum((abs(v) for v in row), iv.mpf(0)) for row in q]
                lower = max([F(1)] + [endpoints(v)[0] for v in row_norm])
                upper = max([F(1)] + [endpoints(v)[1] for v in row_norm])
                scale = interval(lower) + iv.mpf([0, 1]) * (interval(upper) - interval(lower))
                d = [v / scale for v in d]
            probs = [iv.mpf('.5') + v for v in d]
            assert all(endpoints(v)[0] >= 0 and endpoints(v)[1] <= 1 for v in probs)
            pi = [round64(v) for v in probs]
            pn = [round64(1 - v) for v in probs]
            saved = [interval(rational(v) - F(1, 2)) for v in pi]
            ideal_balance, ideal_ratio = balances(a, d, sw)
            saved_balance, saved_ratio = balances(a, saved, sw)
            saved_n = [interval(rational(v) - F(1, 2)) for v in pn]
            n_balance, n_ratio = balances(a, saved_n, sw)
            rounding = [s - v for s, v in zip(saved, d)]
            coarse_price = sum((interval(w) * t * row[4] for w, t, row in zip(sw, rounding, a)), iv.mpf(0))
            full_pi, full_pn = [.5] * len(b), [.5] * len(b)
            for j, i in enumerate(active):
                full_pi[i], full_pn[i] = pi[j], pn[j]
            return {'pi': full_pi, 'pi_N': full_pn, 'rank': rank, 'dps': precision, 'empty': False,
                    'canonical_certificate': {'basis': [[str(v) for v in row] for row in canonical(sb, sx, sm, sw)['basis']],
                                              'log_residual': [{str(p): str(v) for p, v in row.items()} for row in canonical(sb, sx, sm, sw)['residual']]},
                    'active': active, 'log_norm': encode(norm), 'ideal_balance': ideal_balance,
                    'saved_balance': saved_balance, 'ideal_ratio': ideal_ratio,
                    'saved_ratio': saved_ratio, 'complement_saved_balance': n_balance,
                    'complement_saved_ratio': n_ratio,
                    'complement_saved_residual': [str(rational(p) + rational(n) - 1) for p, n in zip(pi, pn)],
                    'rounding_coarse_price': encode(coarse_price),
                    'rounding_a_coefficients': [encode(t * row[2]) for t, row in zip(rounding, a)],
                    'rounding_l_coefficients': [encode(t * row[3]) for t, row in zip(rounding, a)],
                    'delta_interval': [encode(v) for v in d],
                    'probability_interval': [encode(v) for v in probs], 'refinements': fail,
                    'saved_rounding_delta': [encode(s - v) for s, v in zip(saved, d)],
                    'posthoc': incoming is not None}
        except NumericalStop as exc:
            fail.append({'dps': precision, 'reason': str(exc)})
    raise NumericalStop(str(fail))


def certify_scalar(builder, precisions=PRECISIONS):
    refinements = []
    for precision in precisions:
        iv.dps = precision
        try:
            value = builder(iv)
            saved = round64(value)
            return {'saved': saved, 'interval': encode(value), 'dps': precision, 'refinements': refinements}
        except NumericalStop as exc:
            refinements.append({'dps': precision, 'reason': str(exc)})
    raise NumericalStop(str(refinements))


def ideal_delta_builder(b_input, x_input, mu_input, z_builder):
    b, x, mu = [[rational(v) for v in seq] for seq in [b_input, x_input, mu_input]]
    active = [i for i in range(len(b)) if b[i] != x[i]]
    def build(ctx):
        full = [ctx.mpf(0) for _ in b]
        if not active:
            return full
        sb, sx, sm = [[seq[i] for i in active] for seq in [b, x, mu]]
        q, _a, _rank, _norm, _scaled = projector(sb, sx, sm, [F(1)] * len(active))
        z = z_builder(ctx)
        raw = matvec(q, [z[i] for i in active])
        for i, value in zip(active, raw):
            full[i] = value / (2 * ctx.sqrt(17))
        return full
    return build
