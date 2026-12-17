# Synthetic random-personal-target integration

Only `tail.py`, `arrival.py` and `arrival_synthetic.py` are new Python files.
The six frozen fixed-parameter core files are unchanged. No source adapter,
observations, parameter estimation, tau selection or historical forecast is added.
`pi[name,weekday]` is an explicit supplied argument, not a fitted quantity.
Weekdays use integer Unix-epoch civil days (1970-01-01 Thursday), Monday=0.

## Exact target and first-arrival DP

The posterior is for `last_day < origin`. Integration begins at
`origin + 1`; today's unknown key is never part of the future key counter.
The state transition to each future date includes all civil days from the last
posterior, including unknown today. There is no future observation update.

Before future day t, count masses p(k) describe exactly k keys since origin.
The probability that t is target h is p(h-1) pi(t). Then update
p_new(k)=(1-pi(t))p(k)+pi(t)p(k-1). Counts >=22 are absorbing and discarded;
no remaining mass is renormalized. The three h are fixed at 1,5,22.
The residual probability for h after D days is Pr(N_D<h)=sum(k<h)p_D(k).
This finite DP is exact in real arithmetic for the supplied independent weekday
Bernoulli law. It does not assert that law for an actual source.

Each civil day computes ONE log-M vector for all names via the frozen state
propagation and fixed-theta lognormal mean. All three horizons reuse it.
The forecast is the sum of target-date probability times that date's ONE
session RV mean. It is not the expected sum of the first h session marks.
Count DP and weighted forecast sums remain in log-space, including tiny tails.

## Uniform remainder bound

For diagonal |phi_j|<1, diagonal Q, stationary variances v_j and PSD posterior P,
for every n>=0:

|H A^n m| <= sum_j |H_j m_j|,
H A^n P (A^n)' H' <= (sum_j |H_j| sqrt(P_jj))^2,
H Q_n H' <= sum_j H_j^2 v_j.

The PSD inequality follows from |P_jk|<=sqrt(P_jj P_kk); future innovation
variances are v_j(1-phi_j^(2n))<=v_j. Consequently the code stores
log M_sup = alpha + sum|H_j m_j|
 + .5[(sum |H_j|sqrt(P_jj))^2 + sum H_j^2 v_j].
This is not a bound for an arbitrary nonnormal stable transition matrix.
The represented posterior must pass the finite/symmetric/PSD checks; no
posterior projection, jitter or model floor is introduced.

For partial F_D and uncomputed residual mass r_D,
0 <= F-F_D <= M_sup*r_D. If F_D>0, the relative error with denominator F
is at most M_sup*r_D/F_D. Both log upper bounds must satisfy caller-supplied
positive absolute/relative numerical tolerances for ALL17x3 outputs.
The bound is a mathematical truncation bound; binary64 roundoff is independently
checked, not claimed to be directed-rounding interval certification.

An explicit caller resource cap ending before all certificates raises
`IntegrationStop`; it returns no partial forecast. Final overflow/underflow
also stops instead of clipping. Large M_sup is never exponentiated to decide
convergence, so an underflowed displayed tail probability cannot falsely certify
an enormous residual: `log_tail_probability` is authoritative.

## Supplied-array API and checks

`integrate(parameters, mean, covariance, last_day, origin, pi,
absolute_tolerance, relative_tolerance, max_days)` returns forecasts(name,3),
log partials, log tails, log absolute/relative bounds and explicit days used.
All numerical tolerances and resource limits are required arguments. Toy values
are manufactured test settings, not registered scientific hyperparameters.

`advance(log_counts(name,22), probability(name))` exposes the DP step for
independent exhaustive short-path checks. It is not a source interface.

Run: `python3 -W error -m models_v2.gl3v.gibrid.dynamic_joint_a.arrival_synthetic --check`.
Fixtures cover exhaustive2^8 paths, NB masses/longer reference sums, deterministic
weekly/current-day exclusion, constant point marks, negative phi, supremum bound,
17 names, impossible clocks, tiny probabilities and resource/representation STOP.
The independent reference/check under `research_strategy_20261217/a_arrival_independent`
uses its own Gaussian formula, enumeration and NB calculation. No actual source,
RV/Y, closed forecasts, fits, new model candidates or quality evaluations occurred.
