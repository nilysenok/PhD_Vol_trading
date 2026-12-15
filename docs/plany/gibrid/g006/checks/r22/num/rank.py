"""Exact rational span and factor-free logarithmic witness."""
from fractions import Fraction as F
from math import gcd
from mpmath import iv
from portable import frac, text, I, bounds, pack, Stop, digest


def coprime_logs(ratios):
    maps = []
    for ratio in ratios:
        value = frac(ratio)
        if value <= 0:
            raise Stop('nonpositive logarithm base')
        row = {}
        for base, sign in [(value.numerator, 1), (value.denominator, -1)]:
            if base > 1:
                row[base] = row.get(base, 0) + sign
        maps.append(row)
    splits = []
    while True:
        bases = sorted({base for row in maps for base, power in row.items() if power})
        pair = next(((a, b, gcd(a, b)) for i, a in enumerate(bases)
                     for b in bases[i+1:] if gcd(a, b) > 1), None)
        if pair is None:
            break
        a, b, common = pair
        splits.append([str(a), str(b), str(common)])
        for row in maps:
            ca, cb = row.pop(a, 0), row.pop(b, 0)
            for base, power in [(common, ca+cb), (a//common, ca), (b//common, cb)]:
                if base > 1 and power:
                    row[base] = row.get(base, 0) + power
            for base in list(row):
                if row[base] == 0:
                    del row[base]
    bases = sorted({b for row in maps for b in row})
    powers = [[row.get(base, 0) for base in bases] for row in maps]
    for ratio, row in zip(ratios, powers):
        value = F(1)
        for base, exponent in zip(bases, row):
            value *= F(base)**exponent
        if value != frac(ratio):
            raise Stop('GCD witness does not reconstruct base')
    return dict(bases=list(map(str, bases)), powers=powers, gcd_splits=splits)


def rational_basis(columns):
    basis, norms, pivots = [], [], []
    for index, column in enumerate(columns):
        vector = list(column)
        for old, norm in zip(basis, norms):
            coefficient = sum(a*b for a, b in zip(vector, old)) / norm
            vector = [a-coefficient*b for a, b in zip(vector, old)]
        norm = sum(v*v for v in vector)
        if norm:
            basis.append(vector); norms.append(norm); pivots.append(index)
    return basis, norms, pivots


def pivot_rows(columns):
    if not columns:
        return []
    matrix = [list(row) for row in zip(*columns)]
    original, used = list(range(len(matrix))), []
    k = 0
    for j in range(len(columns)):
        pivot = next((i for i in range(k, len(matrix)) if matrix[i][j]), None)
        if pivot is None:
            continue
        matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
        original[k], original[pivot] = original[pivot], original[k]
        used.append(original[k])
        denominator = matrix[k][j]
        matrix[k] = [v/denominator for v in matrix[k]]
        for i in range(k+1, len(matrix)):
            coefficient = matrix[i][j]
            matrix[i] = [a-coefficient*b for a, b in zip(matrix[i], matrix[k])]
        k += 1
    return used


def build(b, x, mu):
    b, x, mu = [list(map(frac, v)) for v in [b, x, mu]]
    if len(b)!=len(x) or len(b)!=len(mu) or any(v<=0 for v in b+x) or any(v<0 for v in mu):
        raise Stop('invalid RN64 geometry inputs')
    active = [i for i in range(len(b)) if b[i] != x[i]]
    sb, sx, sm = [[v[i] for i in active] for v in [b, x, mu]]
    n = len(active)
    a = [1/u-1/v for u, v in zip(sb, sx)]
    columns = [[F(1)]*n, [v-u for u, v in zip(sb, sx)], a,
               [v*m for v, m in zip(a, sm)]]
    basis, norms, pivots = rational_basis(columns)
    residual = [[F(int(i == j))-sum(v[i]*v[j]/norm for v, norm in zip(basis, norms))
                 for j in range(n)] for i in range(n)]
    ratios = [u/v for u, v in zip(sb, sx)]
    witness = coprime_logs(ratios)
    powers = witness['powers']
    reduced = [[sum(row[j]*powers[j][k] for j in range(n))
                for k in range(len(witness['bases']))] for row in residual]
    zero = all(not v for row in reduced for v in row)
    logs = [iv.log(I(v)) for v in ratios]
    remainder = [sum((I(c)*v for c, v in zip(row, logs)), iv.mpf(0)) for row in residual]
    norm = iv.mpf(0) if zero else sum((v*v for v in remainder), iv.mpf(0))
    if not zero and bounds(norm)[0] <= 0:
        raise Stop('nonzero log rank unresolved')
    q = [[I(v) for v in row] for row in residual]
    if not zero:
        q = [[v-remainder[i]*remainder[j]/norm for j, v in enumerate(row)] for i, row in enumerate(q)]
    status = 'empty' if not active else 'exact_dependency' if zero else 'positive_interval'
    proof = dict(active_indices=active, rational_rank=len(basis),
        rank=len(basis)+int(not zero), proof_status=status,
        rational_pivot_columns=pivots, rational_pivot_rows=pivot_rows(columns),
        basis=[[text(v) for v in row] for row in basis], norms=list(map(text, norms)),
        log_bases=list(map(text, ratios)), log_coefficients=[[text(v) for v in row] for row in residual],
        gcd_witness=witness, reduced_log_coefficients=[[text(v) for v in row] for row in reduced],
        log_residual_norm=pack(norm), precision=iv.dps)
    original = [[I(1), I(v-u), I(ai), li, I(ai*m)+li] for u,v,m,ai,li in zip(sb,sx,sm,a,logs)]
    return q, original, proof


def verify(proof, b, x, mu):
    iv.dps = proof['precision']
    expected = build(b, x, mu)[2]
    if digest(expected) != digest(proof):
        raise Stop('rank proof corrupted')
