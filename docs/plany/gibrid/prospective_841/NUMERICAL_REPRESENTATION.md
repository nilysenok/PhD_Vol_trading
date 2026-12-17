# Canonical numerical representation of frozen841 equations

This clarifies implementation of K844/MATH_DRAFT after numerical freeze,
before actual841 source/model inputs or fits. It adds no feature, fitted
parameter, penalty, threshold, candidate, fallback or admission rule.

The declared objective and penalty remain authoritative, not the floating
warm start or a reconstructed Cholesky product. All A/L/S heads share exactly
the same rows, weights, response, original features and common geometry.

1. Native Y_h and the immutable same-origin L_J_h are Float64 source values.
   Only the later HEAD stage rejoins mature responses. Decode both with
   Decimal.from_float and divide under the declared precision40,
   ROUND_HALF_EVEN context. Do not silently substitute a Float64 quotient.
   Save the canonical Decimal response strings for independent replay.
   INPUT remains response-free; no current target is read in either stage.

2. Row weights implement D/(17*n_i) from integer D/counts on the selected
   active rows. Reconstruct their rational numerators/denominators; evaluate
   with the same Decimal40 context in the objective. The stored Float64
   weights remain the declared numerical projection for geometry/rank and
   warm starts. All heads preserve the same exact rational measure.

3. Original feature/geometry Float64 projections, including stored symmetric
   M, decode with Decimal.from_float. Source logs already have their fixed
   Decimal40-then-Float64 definition. Common centers, basis and rank retain
   their registered algorithm; they are not recomputed at higher precision
   in the HEAD stage. Mathematical unit invariance is subject to normal
   rounding error in these projections, not a claim of bitwise identity.

4. Private penalty is (11/17)*sum(beta^2), shared penalty11*sum(shared^2),
   and q penalty11*q'Mq. Use the exact integer/rational constants under the
   Decimal40 context. Hessian blocks are 22/17,22 and22*M, respectively.
   Decode M first, then multiply by Decimal22; do not make a newly rounded
   Float64(22*M) the original penalty. G/JB/M are symmetric by construction:
   deterministic upper-triangle scalar sums followed by a mirrored copy.
   The solver must not silently repair a different input matrix.

5. Float64 Cholesky L satisfies M approximately L L'. R=L' in the registered
   whitening formula. This is a preconditioner only. Original-coordinate
   Decimal40 J and full gradient determine acceptance; infinity norm<=1e-11
   remains unchanged. A transformed-coordinate optimum is insufficient.
   Independent precision55 verification uses the exported canonical source
   data/Decimal constants and checks the original objective and gradient.

No numerical source values, fit or loss selected these conventions. Record
the representation in caller/code locks and immutable coefficient certificates.
