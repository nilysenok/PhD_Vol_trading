# Reserve pure dense-objective/basis framework

PASS, synthetic only. No historical quotes, RV, responses, forecasts,
quality tables, source grants or optimizers were used. This is a reference
framework for later implementation comparison, not acceptance of a caller.
The frozen mathematical specification/precritique was not edited.

The independent original-coordinate objective accumulates the dense
quadratic and all gradient coordinates directly with Decimal40. It uses
half-quadratic Hpen 22/17 privately, 22 shared, and the level block
22*(I+G tensor J_B). All 30 arbitrary-coordinate finite differences in the
compact fixture agree. These differences test algebra; they are not the
registered 1e-11 minimizer certificate. Nested A/L/S objectives match when
new coefficients are zero on exactly the same weighted rows. The compact
fixture uses three private names to check algebra, not to waive the actual
nine-name gate. A separate dimension test checks the full 72 coordinates.

A constructed synthetic response makes a deliberately distorted quadratic
stationary while its original gradient is nonzero. Thus transformed-only
certification is rejected. No optimization or observed response was used
to construct this counterexample. An implementation must still certify its
original frozen matrix/design at the registered threshold.

The natural-cubic basis is independently coded from the truncated-power
formula. Two-node Gaussian roughness agrees with an independent interval
polynomial integral; PSD, linear null space and zero tail curvature hold.
Exact left-CDF boundary fixtures use rational weights. Quote-ratio support
uses exact Fraction identities, independent of Decimal division precision;
trailing-zero equivalents merge, arbitrarily close unequal ratios differ.

Rank projections use one absolute threshold from the whole original
weighted augmented design. Exact and roundoff-level shape duplicates are
rejected, as are duplicate level columns. All private nuisance columns
remain in the projector, including a deliberately deficient nuisance
basis. Inactive query coefficients are structurally zero without 0*NaN;
active missing private coordinates remain unknown.

The first -W error fixture stopped at a small BLAS matrix product warning.
Its cause/correction is preserved in reserve_FIRST_SYNTHETIC_STOP.md.
Explicit einsum(optimize=False) replaced those products; no warning was
suppressed and no model tolerance changed.

Check: `python3 -W error -m docs.plany.gibrid.review_841.reserve_check --check`.
