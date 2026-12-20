"""Independent per-name Fenchel cuts and exact counting of feasible nine-name sets."""

from functools import lru_cache
from itertools import combinations
from math import comb
from operator import index

import numpy as np


def cuts(Z, r, w, limit, x):
    """Return one affine lower bound per name evaluated at every vertex.

    For s = exp(log(r)-x)-1, the conjugate of exp(t)-1-t at s equals
    (1+s)log(1+s)-s. At any vertex j the corresponding minorant is
    s*(log(r)-Z[j]) minus that conjugate. Mixing the columns with common
    simplex weights retains the whole intercept, including the personal limit.
    """
    Z, r, w, limit, x = (np.asarray(a, dtype=float) for a in (Z, r, w, limit, x))
    if r.ndim != 2 or r.shape[1] != 17 or w.shape != r.shape or x.shape != r.shape:
        raise ValueError("expected date-by-name ratios, masses and point")
    if Z.ndim != 3 or not len(Z) or Z.shape[1:] != r.shape or limit.shape != (17,):
        raise ValueError("invalid vertices or personal limits")
    if not (np.isfinite(w) & (w >= 0) & np.isfinite(r) & (r >= 0)).all():
        raise ValueError("negative or nonfinite ratios or masses")
    active = (r > 0) & (w > 0)
    log_r = np.log(r, out=np.zeros_like(r), where=active)
    q = np.subtract(log_r, x, out=np.zeros_like(r), where=active)
    s = np.expm1(q)
    entropy = np.exp(q) * q - s
    small = np.abs(q) < 1e-3
    a = q[small]
    entropy[small] = a**2 * (.5 + a * (1/3 + a * (1/8 + a * (1/30 + a/144))))
    intercept = np.sum(w * (s * log_r - entropy), axis=0) - limit
    terms = np.einsum("mti,ti->im", Z, w * s)
    if not np.isfinite(terms).all():
        # A missing target may also have an unavailable log shift.
        terms = np.einsum("mti,ti->im", np.where(active, Z, 0.), w * s)
    result = intercept[:, None] - terms
    if not np.isfinite(result).all():
        raise ValueError("nonfinite dual contribution on a valid observation")
    return result


@lru_cache(maxsize=1)
def _membership():
    """Each bit is one of the C(17, 9) combinations, each integer one name."""
    n = comb(17, 9)
    packed = [bytearray((n + 7) // 8) for _ in range(17)]
    for pos, group in enumerate(combinations(range(17), 9)):
        byte, shift = divmod(pos, 8)
        for i in group:
            packed[i][byte] |= 1 << shift
    return (1 << n) - 1, tuple(int.from_bytes(bits, "little") for bits in packed)


def count9(witnesses):
    """Count nine-name sets containing no complete forbidden subset."""
    remaining, names = _membership()
    for witness in witnesses:
        forbidden = remaining
        for item in witness:
            i = index(item)
            if not 0 <= i < 17:
                raise ValueError("name outside 0..16")
            forbidden &= names[i]
        remaining ^= forbidden
    return bin(remaining).count("1")


def _check():
    rng = np.random.default_rng(2134)
    shape = 36, 17
    Z = rng.normal(size=(11, *shape))
    r = rng.lognormal(size=shape)
    r[rng.random(size=shape) < .15] = 0
    w = rng.uniform(size=shape) * (r > 0)
    w /= w.sum(axis=0)
    limit = rng.random(17)

    def losses(x):
        ratio = np.where(r > 0, r / np.exp(x), 1.)
        return (w * (ratio - 1 - np.log(ratio))).sum(axis=0) - limit

    worst = 0.
    for _ in range(50):
        weights = rng.dirichlet(np.ones(len(Z)))
        x = np.einsum("m,mti->ti", weights, Z)
        matrix = cuts(Z, r, w, limit, x)
        assert matrix.shape == (17, len(Z))
        value = np.einsum("im,m->i", matrix, weights)
        worst = max(worst, np.max(np.abs(value - losses(x))))
        assert worst < 1e-12
        other = rng.dirichlet(np.ones(len(Z)))
        feasible = losses(np.einsum("m,mti->ti", other, Z))
        assert np.all(np.einsum("im,m->i", matrix, other) <= feasible + 1e-12)
    assert count9([]) == comb(17, 9)
    assert count9([{0}, {1}]) == comb(15, 9)
    assert count9([{0, 1}]) == comb(17, 9) - comb(15, 7)
    assert count9([{0}, {0, 1}, {0}]) == comb(16, 9)
    assert count9([set(range(10))]) == comb(17, 9)
    assert count9([{i} for i in range(9)]) == 0
    assert count9([set()]) == 0
    mixed = [{1}, {3, 5}, {5, 6, 8}, {2, 4, 8, 10}, {0, 4, 7, 9}]
    brute = sum(not any(s.issubset(c) for s in mixed) for c in combinations(range(17), 9))
    assert count9(mixed) == brute
    print(f"PASS 50 mixtures, max contact error {worst:.3g}, 8 subset counts")


if __name__ == "__main__":
    _check()
