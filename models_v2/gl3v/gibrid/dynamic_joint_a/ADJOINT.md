# Technical correction: innovation adjoints without R inverse

The original strong-common fake FAILED before FULL: its Fisher gradient lost
precision at R condition number about2.75e12, while innovation S stayed below
condition3000. That FAIL and all frozen code remain intact. This is a new
computational backend for the SAME J, coordinates, penalty, data and options.
It introduces no R floor, jitter, new tolerance, candidate or parameter prior.

A forward tape uses the Joseph covariance update for stable PSD. Reverse
adjoints use the mathematically equivalent covariance P+ = P−C S^−1 C′.
Every inverse/factor solve uses S; neither R nor Q is inverted. For incoming
post-state adjoints b and symmetric B, C=PH′, K=C S^−1, z=S^−1 nu:
nu_bar=z+K′b;
S_bar=(S^−1−zz′)/2+K′BK−sym[(K′b)z′];
C_bar=−2BK+bz′+H′S_bar;
P_bar=B+sym(C_bar H);
H_bar=S_bar C′+C_bar′P−nu_bar m′;
R_bar=S_bar+diag(nu_bar)/2, alpha_bar=−nu_bar.
The R-diagonal term differentiates observation mean alpha−Rii/2.

Reverse civil propagation uses f=phi^delta, Q_delta=C(1−f²), with stationary
common C0=1 and private Ci=qi/(1−phii²). Its diagonal-P adjoint supplies
C score and phi score; initial prior adds diag(P_bar). Frozen canonical
parameter sensitivities perform the chain rule once. This is a past-fit
likelihood derivative, not a smoothed issued forecast or parameter integration.
The returned future forecast state remains the final forward FILTER posterior.

The corrective optimizer step has an identical `once` function body to the
frozen optimizer step and imports its option validator. Only the fast gradient
backend changes. The corrective wrapper preserves starts,2 solves,winner/tie,
original forward certificate, failures and source/domain checks. No global
module binding is monkeypatched. Original forward certification remains final.

The root-authorized recovery exercise may run once after independent backend
PASS: SAME original PLAN seed/tau/options/wall budget, new output_adjoint1;
original output and FAIL are immutable. A successful fake would demonstrate
that this algorithm can exercise FULL in one informative working-law case,
not parameter recovery, global optimality or historical usefulness.
