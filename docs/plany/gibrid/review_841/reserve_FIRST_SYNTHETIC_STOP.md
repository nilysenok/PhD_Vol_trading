# First reserve pure-framework stop

The first invented-data run under -W error stopped on RuntimeWarning:
divide by zero encountered in matmul, while projecting a finite SVD basis.
No historical values or optimizer were involved. Replaced the two small
BLAS matrix products by explicit einsum(optimize=False), as required by
the draft. No warning suppression, tolerance or model change.
