"""Calendar-only S3 concentration bounds. No files, strategy code or return paths."""

from fractions import Fraction
from itertools import combinations
from math import comb, sqrt

import numpy as np


def dimensions(m, k):
    if type(m) is not int or m not in (36, 48) or type(k) is not int or not 0 <= k < m:
        raise ValueError('calendar or number of exceptional starts')
    return m // 3, m - k


def tail_floor(m, k):
    """Exact rational lower bound with 0.4641 < 2*sqrt(3)-3. Nonpositive residual."""
    d, n = dimensions(m, k)
    return Fraction(n, m)**d * Fraction(4641*d, 10000*(3*d+n-4))


def loss_floor(m, k, h, losses, cap, debt):
    """k unrestricted, h at most +cap, losses at most -debt, all others at most 0."""
    d, n = dimensions(m, k)
    if any(type(x) is not int or x < 0 for x in (h, losses, cap, debt)):
        raise ValueError('expected nonnegative integers')
    if h + losses > n or not cap or not debt:
        raise ValueError('invalid classes')
    zero = n - h - losses
    count = 0
    for i in range(d + 1):
        for j in range(d - i + 1):
            if i * cap <= j * debt:  # tie fails
                count += comb(d, i)*h**i * comb(d-i, j)*losses**j * zero**(d-i-j)
    return Fraction(count, m**d)


def required(m, k, losses, cap, debt, limit):
    _, n = dimensions(m, k)
    if not 0 < limit < 1 or not 0 <= losses <= n:
        raise ValueError('invalid target')
    return next((h for h in range(n-losses+1)
                 if loss_floor(m, k, h, losses, cap, debt) <= limit), None)


def grids():
    """Counts of start indices, with multiplicity. First half then second."""
    rng = np.random.Generator(np.random.PCG64(131))
    for m in (48, 36):
        draws = rng.integers(0, m, size=(10000, m//3))
        c = np.zeros((10000, m), dtype=np.int64)
        np.add.at(c, (np.arange(len(draws))[:, None], draws), 1)
        yield c


def certificate(c, gram, b, scale, d):
    """Exact sufficient test given internal gram=c.T@c, d=row sum. No float comparison."""
    n = len(gram)
    # Caller guarantees at most 2000 rows, 48 columns, d<=16, scale=2**35.
    # Row norm of gram <=2000*16**2, hence every product and row sum fits int64.
    if b.dtype != np.int64 or np.any(b > 2**37) or np.any(b < -(2**37)):
        return False
    residual = scale*np.eye(n, dtype=np.int64) - gram @ b
    error = int(np.abs(residual).sum(axis=1).max())
    if error >= scale:
        return False
    norm = int(np.abs(b).sum(axis=1).max())
    low = int((c @ b.sum(axis=1)).min())
    return low*(scale-error) > d*norm*error


def balanced(c, d):
    """Search a subset with strictly positive balancing weights. False is inconclusive."""
    if (c.dtype != np.int64 or c.ndim != 2 or not 0 < len(c) <= 2000
            or not 0 < c.shape[1] <= 48 or not 1 <= d <= 16
            or np.any(c < 0) or np.any(c > d) or not np.all(c.sum(axis=1) == d)):
        raise ValueError('invalid rows')
    scale = 2**35
    for _ in range(20):
        if len(c) < c.shape[1]:
            return False
        gram = np.einsum('ij,ik->jk', c, c)
        try:
            proposal = np.rint(scale * np.linalg.inv(gram))
        except np.linalg.LinAlgError:
            return False
        if not np.all(np.abs(proposal) <= 2**37):
            return False
        b = proposal.astype(np.int64)
        if certificate(c, gram, b, scale, d):
            return True
        weights = c @ b.sum(axis=1)
        # A tiny positive weight may not survive the integer residual bound.
        c = c[weights > max(0, int(weights.min()))]
    return False


def excluded(m):
    """Three arbitrary starts or triples touching one or two cyclic arcs of months."""
    yield from combinations(range(m), 3)
    arcs = {s: [frozenset((i-a) % m for a in range(s)) for i in range(m)]
            for s in range(3, 8)}
    cases = {a for s in range(4, 8) for a in arcs[s]}
    for s in (3, 4):
        cases.update(a | b for a in arcs[3] for b in arcs[s] if not a & b)
    for case in sorted(tuple(sorted(h)) for h in cases):
        yield case


def calendar_ceiling(caps, guard=Fraction(1, 10**10)):
    """Residual upper sum for a proposed calendar. None means unrestricted month.

    Assumes abs(month) <= 100 for binary64 with default guard, or exact sums at guard=0.
    A nonpositive output rules out passage using the separately verified grid theorem.
    """
    m = len(caps)
    dimensions(m, 0)
    if type(guard) not in (int, Fraction) or guard < 0:
        raise ValueError('exact nonnegative guard required')
    if any(v is not None and type(v) not in (int, Fraction) for v in caps):
        raise ValueError('exact monthly bounds required')
    blocks, holes = [], []
    for j in range(m):
        part = [caps[(j+i) % m] for i in range(3)]
        if None in part:
            holes.append(j)
        else:
            blocks.append(sum(part) + guard)
    if not holes:
        return sum(sorted(blocks)[:-3])
    if tuple(holes) not in excluded(m):
        raise ValueError('exclusions outside verified family')
    return sum(blocks)


def verify_grid(c):
    """Five disjoint groups per exclusion. Never return dates or favourable locations."""
    m = c.shape[1]
    d, _ = dimensions(m, 0)
    if c.shape != (10000, m) or np.any(c < 0) or not np.all(c.sum(axis=1) == d):
        raise ValueError('invalid start grid')
    tally = {s: 0 for s in range(3, 8)}
    for holes in excluded(m):
        keep = np.ones(m, dtype=bool)
        keep[list(holes)] = False
        subset = np.ascontiguousarray(c[(c[:, holes] == 0).all(axis=1)][:, keep])
        for batch in np.array_split(subset, 5):
            if not balanced(batch, d):
                raise ArithmeticError('calendar certificate unavailable')
        tally[len(holes)] += 1
    return tally


def main():
    # 309 / 10**6 is a strict upper bound on the 80% failure budget.
    limit = Fraction(309, 10**6)
    for c in grids():
        m = c.shape[1]
        print('months', m, 'minimum k with tail bound <= budget',
              next(k for k in range(m) if tail_floor(m, k) <= limit))
        for k in (3, 6, 9, 12, 13, 14, 15):
            lower = tail_floor(m, k)
            d, n = dimensions(m, k)
            kurt = 3 + (n-4)/d
            premium = max(0, 1-sqrt(limit/lower))/(2*sqrt(kurt*d))
            print('k, failure floor percent, mean/sd needed', k, float(100*lower), premium)
        for k in (0, 3, 6):
            print('k, losses, h for ratios 1, 2, 3, 5, 10', k, m//4,
                  [required(m, k, m//4, r, 1, limit) for r in (1, 2, 3, 5, 10)])
        print('verified sets by excluded start count', verify_grid(c), flush=True)


if __name__ == '__main__':
    main()
