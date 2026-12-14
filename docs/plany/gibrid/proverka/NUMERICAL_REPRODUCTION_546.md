# K549: numerical reproduction of independent optima

Original pointwise tolerance: rtol=1e-12, atol=1e-14.
Every exceedance is retained; no criterion was changed.

period    h   k     n    fail   max_abs_B
T2019     1   5  4284      0 1.305e-15
T2019     1  22  4284      1 3.036e-14
T2019     1  63  4284      0 7.508e-15
T2019     5   5  4284      0 1.416e-15
T2019     5  22  4284      1 1.910e-14
T2019     5  63  4284      0 6.580e-15
T2019    22   5  4284      0 1.332e-15
T2019    22  22  4284      0 1.776e-14
T2019    22  63  4284      0 5.948e-15
extended  1   5 39930      0 4.417e-15
extended  1  22 39930      9 3.176e-14
extended  1  63 39930      0 2.356e-14
extended  5   5 39862      0 6.849e-15
extended  5  22 39862      0 3.619e-14
extended  5  63 39862      0 1.181e-14
extended 22   5 39573      0 4.177e-15
extended 22  22 39573      2 3.671e-14
extended 22  63 39573      0 1.710e-14
full      1   5 39488      0 4.417e-15
full      1  22 39488      9 3.176e-14
full      1  63 39488      0 2.356e-14
full      5   5 39488      0 6.849e-15
full      5  22 39488      0 3.619e-14
full      5  63 39488      0 1.181e-14
full     22   5 39488      0 4.177e-15
full     22  22 39488      2 3.671e-14
full     22  63 39488      0 1.710e-14

B failures: 24 / 752043.
Maximum absolute B difference: 3.6706748751669244e-14.
Frozen replay uses independently checked primary parameters.
Its complete original-threshold PASS is in CHECK_FROZEN_546.txt.
The independent-optimizer FAIL is retained separately.
