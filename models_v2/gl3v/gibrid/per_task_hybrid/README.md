# Minimal causal51-task hybrid prototype — manufactured inputs only

This package has no source/archive/model imports, loaders, optimizer, actual
hyperparameters or authorization framework. It never trains closed K14/LG,
recreates H152, or changes the frozen DYN842 experiment. Quotes and task policies
are explicit caller-supplied values. `SOURCE_ADAPTER=False`.

The controller accepts exactly17x3 task policies and one explicit context_size.
Contexts must be one-dimensional with that exact size; all selected coordinates
must be inside it. Issued contexts are tuples and public ledger views are read-only. Feature coordinates/scales,
kernel (Gaussian/Laplace), memory/window, uncertainty/prior/action strength,
peer scope and allowed experts can differ across tasks. These inputs are NOT
learned or declared optimal by this prototype. A future frozen learning map may
be calibrated on qualified own DEV; its rows never become H152-relative history.
The prototype learns local conditional ratios, peer pooling and uncertainty from
already issued, matured H152-relative rows; then selects different expert/action
families and shrink weights. One task can remain H152-only.

H152/K14/LG quotes are accepted only with LATE information-clock tags. Own
I09 estimates are HELD at the same LATE phase; current origin/branch must match.
Unavailable H152 gives an unavailable full-hybrid result, not an L_J replacement.
Missing2016/T-validation archive is therefore not silently repaired. A new accepted
H152-compatible period begins with an EMPTY ledger and returns the baseline until
its own issued targets mature. There is no2017+ rule/hyperparameter selection API.
Actual provenance remains the future adapter's responsibility, not this fake flag.

Every issue stores immutable context and the exact anchor/version used. Feedback
is used only if its own target<current origin, receipt already known, and branch,
mark version, context schema and anchor compatibility match. Even same-day LATE
labels are not learned. Physical-target inconsistencies and duplicate receipts
fail. A second issue for the same (task, origin, branch), even under a new ID,
fails. HELD09 requires actual available stamp no later than origin I09. A changed parameter version can share a declared compatibility group;
changed source/code semantics cannot be retroactively substituted into old rows.
No cross-origin immature horizon forecasts act as labels.

Conditional means use task-specific past kernels. Local/peer influence is grouped
by whole market target-date blocks, including duplicated horizons; duplicated peer
tasks on the same blocks do not manufacture independent sample size. Pooling is
data-dependent through local noise, peer noise and heterogeneity. Without peers,
prior shrink uses effective whole-block mass: (sum max_weight_per_block)^2 /
sum(max_weight_per_block^2), not the number or total weight of issued rows.
Repeated identical target rows cannot increase this support proxy. Different
legitimate issued contexts may still change the fitted conditional mean. Positive prior
uncertainty remains. This is a working cluster proxy, NOT a valid confidence interval,
nominal p-value or protection against regime change/hyperparameter-selection error.
Finite positive uncertainty intervals and sufficient own clusters are required for
an action; otherwise accepted H152 is retained. Unknown needed context is not zero.

One convex log-ray action is solved against each eligible expert and the declared
OWN_ERROR target H152*rhat. All use the same risk interval and anchor barrier;
exact ties keep H152. The latter is OLD conditional calibration, not new architecture.
Without it forecasts cannot escape the expert hull: the oracle mean outside that
hull leaves excess QLIKE mu/f_clip-1+log(f_clip/mu). The fake envelope test checks
that error calibration can exceed a bank whose largest quote is1.1. No actual
capacity/capture percentage is inferred. The barrier keeps positive anchor weight.

Bank eligibility is source/clock/numerical correctness, fixed BEFORE DYN842 quality,
not selecting standalone all24/all6 winners afterwards. A technical failed point is
ineligible. The old DYN842 standalone verdict/gates remain untouched; a new whole
hybrid must satisfy its own preregistered original goals. This principle needs
protocol approval before actual bank use and does not confer source permission.

Scientific reuse: H152 private hierarchy, EWA/FEEDBACK618 competence, BAND589
robust transfer and previous conditional-error heads. The new research question is
whether the DYN842 joint temporal expert/its qualified diagnostics add transferable
per-task information under this causal policy. Sharing the same past information
or merely renaming a calibration layer is not novelty. The prototype cannot prove
relative H152 performance without a qualified baseline bridge; ownDEV is not that proof.

Run only manufactured fixtures:
`python3 -W error -m models_v2.gl3v.gibrid.per_task_hybrid.synthetic`.
They cover51 policies, distinct families/features/kernel/memory/shrink, strict
maturity/future poison, source-version/branch/clock mismatch, cold/unavailable
baseline, clustered peers and beyond-bank error action. No actual source, RV/Y,
closed values, numerical DYN changes, fits, quality scores or attempt increments.
Review regression command:
`python3 -W error -m models_v2.gl3v.gibrid.per_task_hybrid.review_synthetic`.
