# First actual checker STOP preserved

Authorized attempt0 stopped in independent rank_spectra at numpy.linalg.pinv.
Its internal np.matmul emitted RuntimeWarning divide-by-zero under -W error.
The frozen input designs are finite (the rank checker explicitly verifies
finite singular spectra); no primary table mismatch was reached.

This is a numerical-backend/checker failure, not a mathematical or model
failure. The checker now forms the same Moore-Penrose inverse from SVD
using explicit contraction, with reciprocal only on singular values above
THE SAME original augmented threshold 1e-12*sigma_max. No source masks,
model coefficients, forecasts, statistical tolerances or thresholds changed.
No warnings are suppressed. deep_check_attempt0.log remains unchanged.
Pure regression suite was rerun successfully before authorized attempt1.
