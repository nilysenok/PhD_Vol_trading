"""Finite design of the S3 test. Synthetic integer positions only, no economic path."""

from itertools import combinations
from math import comb
import numpy as np


def masks(starts, months):
    """Bit i is set in mask j if synthetic row i does not touch month j."""
    blocks = ((starts[:, :, None] + np.arange(3)) % months).reshape(len(starts), months)
    covered = np.zeros((len(starts), months), dtype=bool)
    covered[np.arange(len(starts))[:, None], blocks] = True
    return [int.from_bytes(np.packbits(~col, bitorder='little').tobytes(), 'little')
            for col in covered.T]


def bounded_count(bits, ceiling):
    # Python 3.9 compatibility for int.bit_count. Stop once the incumbent is reached.
    count = 0
    while bits and count < ceiling:
        count += 1
        bits &= bits - 1
    return count


def minimum_misses(omitted, size, rows):
    """Exact minimum. No label, index or optimal arrangement is returned."""
    if not 1 <= size <= len(omitted) or rows <= 0:
        raise ValueError('invalid support')
    if any(x < 0 or x.bit_length() > rows for x in omitted):
        raise ValueError('bit outside rows')
    best = rows
    total = 0
    for prefix in combinations(range(len(omitted) - 1), size - 1):
        possible = (1 << rows) - 1
        for i in prefix:
            possible &= omitted[i]
        for j in range(prefix[-1] + 1 if prefix else 0, len(omitted)):
            residual = possible & omitted[j]
            total += 1
            if count_below(residual, best):
                best = bin(residual).count('1')
    if total != comb(len(omitted), size):
        raise ValueError('incomplete enumeration')
    return best


def count_below(bits, ceiling):
    if hasattr(int, 'bit_count'):
        return bits.bit_count() < ceiling
    return bounded_count(bits, ceiling) < ceiling


def concentrated(omitted, rows):
    """Minima over one or two cyclic arcs, returning counts only."""
    n = len(omitted)
    arcs = [[(1 << rows) - 1] * n]
    single, double = {}, {}
    for length in range(1, n + 1):
        arcs.append([arcs[-1][i] & omitted[(i+length-1) % n] for i in range(n)])
        single[length] = min(bin(x).count('1') for x in arcs[length])
        best = single[length]
        for a in range(1, length//2 + 1):
            for left in arcs[a]:
                for right in arcs[length-a]:
                    if count_below(left & right, best):
                        best = bin(left & right).count('1')
        double[length] = best
        if length >= 12 and single[length] <= 4:
            break
    return single, double


def support():
    rng = np.random.Generator(np.random.PCG64(131))
    for months in (48, 36):
        starts = rng.integers(0, months, size=(10000, months // 3))
        omitted = masks(starts, months)
        yield (months, {n: minimum_misses(omitted, n, 10000) for n in (4, 5)},
               *concentrated(omitted, 10000))


if __name__ == '__main__':
    print('Only PCG64(131) month indices. NumPy', np.__version__)
    for n, lower, one, two in support():
        print('months', n, 'minimum rows without positive months', lower)
        for k, table in enumerate((one, two), 1):
            width = min(s for s, m in table.items() if m <= 4)
            print(k, 'arcs, misses at length 12', table[12], 'required span',
                  width, 'misses below and at it', table[width-1], table[width])
