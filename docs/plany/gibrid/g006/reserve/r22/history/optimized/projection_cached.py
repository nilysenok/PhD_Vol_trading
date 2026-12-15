"""Certified five-column projection; ambiguous rank stops, never truncates."""
from fractions import Fraction
import mpmath as mp
from real import (real, log, maximum, evaluate, rn_interval, ivmax,
                  PRECISIONS, NumericalStop)


def matrix(B, X, mu):
    rows = []
    for b, x, m in zip(B, X, mu):
        b, x, m = real(b), real(x), real(m)
        values = [b.rational, x.rational, m.rational]
        if any(q is None or Fraction.from_float(float(q)) != q for q in values):
            raise ValueError('exact saved binary64 values required')
        if b.rational <= 0 or x.rational <= 0 or m.rational < 0:
            raise ValueError('saved positive binary64 prices required')
        a, ell = 1/b-1/x, log(b/x)
        rows.append([real(1), x-b, a, ell, a*m+ell])
    return rows


def rational_span(vector, previous):
    if any(v.rational is None for v in vector):
        return False
    basis = []
    for old in previous:
        if any(v.rational is None for v in old):
            continue
        v = [x.rational for x in old]
        for pivot, row in basis:
            c = v[pivot]
            v = [a-c*b for a, b in zip(v, row)]
        pivot = next((i for i, x in enumerate(v) if x), None)
        if pivot is not None:
            c = v[pivot]
            basis.append((pivot, [x/c for x in v]))
    v = [x.rational for x in vector]
    for pivot, row in basis:
        c = v[pivot]
        v = [a-c*b for a, b in zip(v, row)]
    return not any(v)


def dot(left, right, weights):
    return sum((w*a*b for a, b, w in zip(left, right, weights)), mp.iv.mpf(0))


def rational_difference(left, right):
    terms, constant = {}, Fraction(0)
    def collect(expr, coefficient):
        nonlocal constant
        if expr.rational is not None:
            constant += coefficient*expr.rational
        elif expr.op == '+':
            for arg in expr.args: collect(arg, coefficient)
        elif expr.op == 'neg': collect(expr.args[0], -coefficient)
        else: terms[expr] = terms.get(expr, Fraction(0))+coefficient
    collect(left, Fraction(1))
    collect(right, Fraction(-1))
    return real(constant) if all(v == 0 for v in terms.values()) else None


def projector(rows, weights, mu_constant, cache):
    n = len(rows)
    raw = [list(c) for c in zip(*rows)]
    # Exact equality of rows proves an upper bound on rank.
    rank_bound = len(set(tuple(row) for row in rows))
    basis, norms, kept, proofs = [], [], [], []
    for j, column in enumerate(raw):
        proof = None
        if rational_span(column, kept): proof = 'exact rational span'
        elif j > 0 and all(x == column[0] for x in column): proof = 'constant column'
        elif j == 4 and mu_constant: proof = 'd0=mu*a+l with common exact mu'
        elif j == 4:
            remainder = [rational_difference(a, b) for a, b in zip(column, raw[3])]
            if all(x is not None for x in remainder) and rational_span(remainder, kept):
                proof = 'd0-l lies in exact rational column span'
        if not proof and len(basis) == rank_bound:
            proof = 'exact equal-row rank upper bound'
        if proof:
            proofs.append([j, proof])
            continue
        scale = real(1)
        for x in column:
            scale = maximum(scale, abs(x))
        v = [evaluate(x/scale, cache) for x in column]
        for old, norm in zip(basis, norms):
            coefficient = dot(old, v, weights)/norm
            v = [x-coefficient*y for x, y in zip(v, old)]
        norm = dot(v, v, weights)
        if not norm.a > 0:
            raise NumericalStop('nonzero rank not certified')
        basis.append(v)
        norms.append(norm)
        kept.append(column)
    q = [[mp.iv.mpf(int(i == j))-sum(
        (v[i]*v[j]*weights[j]/norm for v, norm in zip(basis, norms)), mp.iv.mpf(0))
          for j in range(n)] for i in range(n)]
    return q, len(basis), proofs


def matvec(a, x):
    return [sum((u*v for u, v in zip(row, x)), mp.iv.mpf(0)) for row in a]


def balances(rows, weights, delta):
    reports = []
    for column in zip(*rows):
        terms = [w*a*d for w, a, d in zip(weights, column, delta)]
        raw = sum(terms, mp.iv.mpf(0))
        scale = ivmax(mp.iv.mpf(1), sum((abs(x) for x in terms), mp.iv.mpf(0)))
        residual = abs(raw)/scale
        if not residual.b <= mp.iv.mpf('1e-12').a:
            raise NumericalStop('direct normalized balance exceeds threshold')
        reports.append({'raw': str(raw), 'normalized': str(residual)})
    return reports


def certify(B, X, mu, z, weights=None, input_delta=None, frozen_cache=None):
    if not (len(B) == len(X) == len(mu) == len(z) == 17):
        raise ValueError('global 17-name vector required')
    weights = [real(1)]*17 if weights is None else list(map(real, weights))
    if len(weights) != 17 or any(w.rational is None or w.rational < 0 for w in weights):
        raise ValueError('nonnegative exact weights required')
    active = [i for i in range(17) if real(B[i]) != real(X[i]) and weights[i].rational > 0]
    all_rows = matrix(B, X, mu)
    if not active:
        posthoc = input_delta is not None
        return {'pi': None if posthoc else [0.5]*17,
                'pi_N': None if posthoc else [0.5]*17, 'rank': 0,
                'active': [], 'empty_posthoc': input_delta is not None,
                'status': 'NA_EMPTY_SUPPORT' if posthoc else 'CERTIFIED',
                'structural': 'empty active support', 'digits': 0,
                '_delta': [mp.iv.mpf(0) for _ in range(17)]}
    rows = [all_rows[i] for i in active]
    same_mu = len(set(real(mu[i]) for i in active)) == 1
    last_error = ''
    for precision in PRECISIONS:
        mp.iv.dps = precision
        cache = {} if frozen_cache is None else dict(frozen_cache(precision))
        try:
            w = [evaluate(weights[i], cache) for i in active]
            q, rank, proofs = projector(rows, w, same_mu, cache)
            if input_delta is None:
                v = [evaluate(real(z[i]), cache) for i in active]
                if any(x.a < 0 or x.b > 1 for x in v):
                    raise ValueError('score outside [0,1]')
                delta = [x/(2*mp.iv.sqrt(17)) for x in matvec(q, v)]
                if rank == len(active) or len(set(real(z[i]) for i in active)) == 1:
                    # Full row rank or constant score annihilated by column one.
                    delta = [mp.iv.mpf(0) for _ in active]
            else:
                original = input_delta(precision) if callable(input_delta) else input_delta
                if len(original) != 17:
                    raise ValueError('17-name ideal correction required')
                v = [original[i] if callable(input_delta) else evaluate(real(original[i]), cache)
                     for i in active]
                if any(x.a < -mp.iv.mpf('0.5') or x.b > mp.iv.mpf('0.5') for x in v):
                    raise ValueError('posthoc input correction outside [-1/2,1/2]')
                operator = mp.iv.mpf(1)
                for row in q:
                    operator = ivmax(operator, sum((abs(x) for x in row), mp.iv.mpf(0)))
                delta = [x/operator for x in matvec(q, v)]
            pi = [mp.iv.mpf('0.5')+x for x in delta]
            pn = [mp.iv.mpf('0.5')-x for x in delta]
            saved = [rn_interval(x) for x in pi]
            negative = [rn_interval(x) for x in pn]
            if any(x < 0 or x > 1 for x in saved+negative):
                raise NumericalStop('saved probability bounds')
            iv_rows = [[evaluate(x, cache) for x in row] for row in rows]
            ideal = balances(iv_rows, w, delta)
            ds = [evaluate(real(x)-Fraction(1, 2), cache) for x in saved]
            dn = [evaluate(real(x)-Fraction(1, 2), cache) for x in negative]
            rounded = balances(iv_rows, w, ds)
            rounded_n = balances(iv_rows, w, dn)
            result = {'pi': [0.5]*17, 'pi_N': [0.5]*17, 'active': active,
                      'rank': rank, 'digits': precision, 'rank_proofs': proofs,
                      'status': 'CERTIFIED', 'empty_posthoc': False,
                      'ideal_balance': ideal, 'saved_balance': rounded,
                      'saved_N_balance': rounded_n,
                      'ideal_delta': [str(x) for x in delta],
                      'rounding_delta': [str(a-b) for a, b in zip(ds, delta)]}
            result['_delta'] = [mp.iv.mpf(0) for _ in range(17)]
            for j, i in enumerate(active):
                result['pi'][i], result['pi_N'][i] = saved[j], negative[j]
                result['_delta'][i] = delta[j]
            return result
        except NumericalStop as error:
            last_error = str(error)
    raise NumericalStop('projection unresolved through 768 digits: '+last_error)


def geometry(left, right):
    d, u = left['_delta'], right['_delta']
    nd = sum((x*x for x in d), mp.iv.mpf(0))
    nu = sum((x*x for x in u), mp.iv.mpf(0))
    product = sum((x*y for x, y in zip(d, u)), mp.iv.mpf(0))
    cosine = str(product/mp.iv.sqrt(nd*nu)) if nd.a > 0 and nu.a > 0 else None
    def sign(x):
        return 1 if x.a > 0 else -1 if x.b < 0 else 0 if x.a == x.b == 0 else None
    signs = [(sign(x), sign(y)) for x, y in zip(d, u)]
    return {'norm_D_squared': str(nd), 'norm_U_squared': str(nu),
            'cosine': cosine, 'sign_flips': sum(a*b < 0 for a, b in signs if a and b),
            'unresolved_signs': sum(a is None or b is None for a, b in signs),
            'zero_D': sum(a == 0 for a, b in signs), 'zero_U': sum(b == 0 for a, b in signs)}
