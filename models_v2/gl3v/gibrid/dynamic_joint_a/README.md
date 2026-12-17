# Synthetic-only A core

This package evaluates the fixed working law in A_DESIGN/A_ESTIMATION.
It does not load source data, fit parameters, choose tau or create model forecasts
for historical rows. Point means refer to a fixed future civil date, not yet
the random h-th personal target. No parameter-posterior integration is performed.

Canonical theta order: a[m],lambda[m],kappa[g,1..m],chi[m],row-major lower L;
diagonal L coordinates are logs. Location c is an explicit supplied past reference.
The quadratic penalty is ||theta||²/(2 tau²), with tau required as an argument.
Finite binary64 representation failures raise errors; there are no scientific
floors, jitter, clipping or muted warnings. No optimizer or derivative certificate
is implemented in this first fixed-parameter core. A small full-model gradient
at the embedded diagonal point would not certify a local minimum.

Each civil day propagates the full posterior once. A same-day augmented Gaussian
noise vector with covariance R supports algebraically exact conditional receipt
batches, without independent marginal reuse of correlated errors. The production
DATED path will supply one whole chronological same-day batch; split batches here
provide a mathematical consistency test, not an out-of-order arrival framework.
Duplicate keys fail, including previously quality-invalid keys. ZERO/MISSING/INVALID
retain their typed key and do not enter a positive lognormal likelihood. This is
not a resolution of the future source-quality observation-domain contract.

State arrays are immutable. Receipt processing returns a new state. Later updates
cannot revise an earlier issued posterior. Innovation NLL includes the RV-density
Jacobian sum(log RV), so a unit change shifts NLL by the corresponding constant;
the posterior/penalty remain invariant and RV point means change by those units.

Run invented fixtures:

```
python3 -W error -m models_v2.gl3v.gibrid.dynamic_joint_a.synthetic
```

Tests cover full versus correlated split receipt, masked invalid marks, duplicate
rejection, covariance PSD, causal poison, units, null embedding and17 names.
Independent full stacked-Gaussian verification is a separate review, not replaced
by the primary fixtures. No historical source/RV/Y/closed forecasts were read.
