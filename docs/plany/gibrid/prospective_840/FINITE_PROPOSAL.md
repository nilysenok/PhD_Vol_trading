# Finite level/shape proposal: implementation mathematics only

17.12.2026. Refinement of OPTIONS_DISCUSSION, **not a card or registered
numerical algorithm**. Source qualification pending. No new quotes/source
states,839 quality, targets, forecasts or historical fits read/computed.
K, support/rank thresholds, all ridge/roughness/cap constants remain
symbols until source admission and pre-card independent critique.
Pure examples below use invented numbers, not suggested HP.

## Fixed prefix geometry, one common measure

At each existing native cut use exactly the same mature/source-known rows
R, active names, denominators and original masks for A,L,S. Put
w_si=D/(17*n_i), D=number of distinct origins in R; n_i=eligible rows of
active i. No row/weight for n_i=0. All original native support gates remain.
For common geometry aggregate a_s=sum_i w_si first:17 copies are not17
independent quote innovations. Weighting is an empirical design measure,
not an independence assumption or new nominal statistical test.

ell_s=log(v1_s), r_s=log(v2_s)-log(v1_s). Common prefix means use a_s:
x_s=ell_s-m_ell, u_s=r_s-m_r, C_s=c_s-m_c. c is the single admitted
observation-age/vintage-age/calendar basis from OPTIONS_DISCUSSION,
without an extra constant; alpha is the explicit common intercept.
No query centering. Future rows/revisions never alter old means/geometry.
Missing paired input uses common parent fallback for all heads as already
specified; the paired-known mask is itself common information, so A/L
are source-free only conditional on that same mask.

## Exact finite natural-cubic basis

Take symbolic K>=0 interior knots. Boundary a=min x_s, b=max x_s over
positive-weight prefix origins. Interior t_j is the weighted left-quantile
at j/(K+1), j=1..K. All K+2 knots kappa_1<...<kappa_(K+2) must be distinct;
a=b or a tied/boundary interior knot gives structural STOP. Do not lower K,
drop convenient source columns or move knots after observing Y.

For L0=K+2 total knots, define

    d_j(x)=[(x-kappa_j)_+^3-(x-kappa_L0)_+^3]/(kappa_L0-kappa_j),
    n_j(x)=[d_j(x)-d_(L0-1)(x)]/(b-a)^2, j=1..K,
    B(x)=(x,n_1(x),...,n_K(x)).

Thus d_B=K+1 nonconstant columns; alpha is separate. B is C2, and its
second derivative vanishes outside[a,b]: the cubic/quadratic right-tail
terms cancel, leaving linear tails. Center columns by prefix means:
P(x)=B(x)-m_B. Query uses the frozen knots/m_B, including outside support.
No empirical winsorization, linear extrapolation refit or adaptive knot count.

A finite level nuisance is

    g(C,x)=theta'P(x)+C' Eta P(x),  Eta in R^(d_c x d_B).

Full shared design is [1,C,P,vec(C tensor P)], with one deterministic
row-major interaction order. Constant columns/duplicates are not silently
removed. Existing private Z_i beta_i uses precisely the registered native
KGE coordinates and inactive-name rule, unchanged in A,L,S.

## One positive penalty and nested convex training

For each h separately, on common rows and weights:

    A: b_si=Z_si beta_i + alpha + gamma_c'C_s;
    L: b_si=A + g(C_s,x_s);
    S: b_si=L + gamma_r*u_s.

No personal option slopes, free kappa or alternative quote transforms.
Parameter counts: if m active names and native Z dimension d_z,
d_A=m*d_z+1+d_c; d_L=d_A+(d_c+1)*(K+1); d_S=d_L+1.
The counts do not measure independent information; source updates must
still meet separately frozen source/innovation support before any fitting.

Let G=E_a[(1,C)(1,C)']; J_B=integral_a^b B''(x)B''(x)'dx. For
q=(theta,Eta_row1,...,Eta_rowdc), roughness is

    q' (G tensor J_B) q
    = E_a integral_a^b [d2 g(C,x)/dx2]^2 dx >=0.

A computationally exact polynomial quadrature uses two Gauss nodes per
knot interval: B'' is piecewise linear, so its product is quadratic.
This node count is an integration identity, not a forecasting HP.
J_B has a linear null space. Use one symbolic positive base ridge
lambda_0 and one positive roughness lambda_R, not a menu of separate
coefficient-specific tuning constants:

    penalty_A=lambda_0[(sum_i ||beta_i||^2)/17+alpha^2+||gamma_c||^2];
    penalty_L=penalty_A+lambda_0||q||^2+lambda_R q'(G tensor J_B)q;
    penalty_S=penalty_L+lambda_0 gamma_r^2.

Private/common fixed17 scaling is explicit; inactive beta=0. Same terms
for shared coordinates in every head, with no penalty cross-term involving
gamma_r. Penalized intercept is intentional; unit invariance below does
not rely on an unpenalized alpha. Numeric lambda_0/lambda_R remain unchosen.

Train un-clipped ordinary objective

    J= sum_(s,i) w_si [rho_si exp(-b_si)+b_si] + penalty,
    rho_si=Y_si / own immutable issued native denominator_si >0.

It is convex; positive ridge gives a positive Hessian lower bound on the
active parameter space and a unique/coercive minimizer. Actual solver and
numeric certificate tolerances are a later card decision, not chosen here.
A embeds into L by q=0; L embeds into S by gamma_r=0. Both embeddings
preserve **exactly** row measure, predictions, old penalty and objective.
Therefore min J_S<=min J_L<=min J_A. This does not prove a smaller raw
training QLIKE without penalty, any heldout gain, or all-nonlinear source
information. Ridge can uniquely fit a statistically unidentified design.

Issued f=F*exp(clip(b,-Bcap,Bcap)), common symbolic Bcap and unchanged
fallback for all heads. The clipping applies only at issue: no claim that
training J remains convex after replacing b by clip(b) inside the loss.
Raw QLIKE/profile/scale diagnostics refer to the issued capped f as in the
original protocol; arbitrary separate feature costs are not identified.

## Identifiability and nonlinear-level counterexample

Before Y/loss, first require the whole level/interaction block to have its
full declared innovation rank modulo A; otherwise structural STOP for this
finite parameterization, not adaptive column/knots deletion. Then form full
weighted X_L including private Z, nuisance level,
age/calendar and interactions; check residual of sqrt(W)u against X_L.
At each stage use one frozen absolute tolerance derived from the augmented
old+new design for BOTH the nuisance projection truncation and new residual
rank; do not use a different SVD rcond for projection. For shape its
reference is sigma_max([sqrt(W)X_L,sqrt(W)u]), not the roundoff
scale of the residual itself. Exact u=2*x+3*C_1 is a duplicate, even if a
machine-SVD reports a tiny nonzero residual. Ridge splitting across duplicate
columns can improve penalized J without a new predictive function; source
shape interpretation therefore requires the prefit residual/support gate.

Conversely u=x^2 can be deterministic nonlinear level information while
outside a finite chosen N_K. Passing this residual gate and S beating L
would identify only extra usefulness beyond this fixed finite class, not
information beyond sigma(level,age,history), nor a physical causal effect.
The fixed richer-H calibration diagnostic in OPTIONS_DISCUSSION may reveal
remaining level misspecification, but it does not select K or become a
new trained candidate after inspecting outcomes.

S/L refits private/common coefficients. To describe a same-fit mechanical
shape contribution, freeze S coefficients and set centered u=0 in query:
raw delta=gamma_r*u; issued delta=clip(b_S)-clip(b_S-gamma_r*u), not
clip(gamma_r*u). It is common log-scale before caps on jointly ready names.
Different ratios after clipping/masks are not stock-specific option response.
No such counterfactual values are calculated here and it is not an extra
model candidate; any later attribution must be preregistered before fit.

## Literal unit invariance and boundaries

For fixed positive scales v1'=a1*v1, v2'=a2*v2:
ell'=ell+log(a1), r'=r+log(a2/a1). The same prefix-weight means shift by
those constants, hence x,u,C, knots, centered P, interactions, penalty,
optimizer and issued forecasts are unchanged. This works with penalized
alpha. It assumes unchanged admitted units/masks and constant scale within
prefix/query version. Time-varying rescale/method changes remain source STOP,
not an invariance theorem. No quote is converted into MOEX physical RV.

Pure fixtures: exact nested objectives at zero new coefficient; basis and
roughness PSD/linear tails; constant unit changes; frozen-prefix invariance
to appended future rows; tied knots STOP; explicit nonlinear-level caveat.
No fitted coefficients/optimal losses, historical forecasts or HP search.
Next step is source qualification and independent math critique, then one
finite pre-card choice of K/knots/penalties/support/cap/solver before values.
Existing source570/option-family predecessors remain; this spline machinery
is a finite matched control, not a claim of a new source or new method family.
