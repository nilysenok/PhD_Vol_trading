# First independent fixture STOP retained

Initial `-W error` run stopped at the checker's finite matrix-vector product
`b_l=b_private+l[origin]@lower_beta` with NumPy RuntimeWarning:
`divide by zero encountered in matmul`. The operator contains no division;
its operands are finite manufactured design/coefficient arrays. No source,
Y, forecast, optimizer or primary implementation was involved or changed.

The checker uses explicit einsum contraction for these matrix-vector
products, avoiding this platform BLAS floating-status warning. Algebra,
fixtures and tolerances remain unchanged. The retained failure is a checker
backend issue, not a basis/penalty result or a model experiment.

A second checker-only assertion required bit identity between contractions
with three versus twelve columns (the latter nine coefficients zero).
Summation order gives ordinary roundoff; the algebraic embedding does not
claim floating-point bit identity. This assertion now uses 1e-16 absolute
and relative tolerance, explicitly a synthetic arithmetic check, not a
forecast/admission tolerance. Primary code and fixtures stay unchanged.
