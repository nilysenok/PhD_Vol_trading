# DYN842: numerical preregistration draft

**DRAFT: no source adapter/read/fit/quality authority.** One new raw-process
component, DYN842_J, against literal dynamic-diagonal DYN842_D. These names
are unrelated to A841/L841/S841 or the legacy queue819 penalty suffix J.
This is not a universal optimal architecture for51 tasks and not the completed
H152 hybrid. All original goals, closed components and previous results remain.

## 1. Information, source domain and comparison clock

Fixed17: AFLT,ALRS,HYDR,IRAO,LKOH,LSRG,MGNT,MOEX,MTLR,MTSS,NVTK,
OGKB,PHOR,RTKM,SBER,TATN,VTBR. Raw fields: canonical ticker/date/rv and
existing typed quality/key metadata. No new source or closed model retraining.
Qualified DEV branches only: full through2016, T2019-prefix through2018;
T2019 here is the branch name, not permission to read numerical2019.

STATE9 uses raw dates STRICTLY BEFORE origin s; fit uses only dates<cut.
Coverage/key likelihood starts fixed09.06.2014, not declaredJanuary; earlier
absence is source truncation, not negative trading examples. Positive valid-RV
law is selected from published zero0 metadata. Known IRAO20.01.2015 invalid
identity is excluded from measurement likelihood; its KEY/ordinal step remains.
Quality/missingness ignorability is an explicit working assumption. A new zero,
nonfinite or unqualified revision is typed source/domain failure, not floor/clip,
future-valid selection or silent clock compression. Source adapter is still false.

Produce for every civil s and all17 names/h1,h5,h22. Native evaluation uses
exact previous origins, targets and positive-target mask; no origin/target shift.
HELD9 means the unchanged STATE9 forecast is also held available at a common
**conditional LATE(s) phase**, after same-date closed inputs are available.
It is not recomputed using RV_s. This does not relabel H152 as a09 forecast.
No historical18:00/18:30 timestamp is asserted. LATE availability is a proposed
conditional replay scope requiring review, not a proved historical delivery clock.

B/XP/T0/C_J/L_J/F835 are own DEV rules, not closed K14/LG/H152. H152 is
absent from old24 controls; full2018 archive extraction is a separate purpose,
2016 H152 is currently UNAVAILABLE and T2019-val2018 bridge is unconfirmed.
Missing H152 is not a win/zero loss/drop. Any permitted H1522018 comparison
is tagged HELD9-versus-LATE, with information-set asymmetry explicit. It cannot
complete original6-goal/H152/final admission. Baseline bridge remains PENDING.

## 2. One process law and one estimation procedure

Use [A_DESIGN](../research_strategy_20261217/A_DESIGN.md) and
[A_ESTIMATION](../research_strategy_20261217/A_ESTIMATION.md): one persistent
factor+17 idiosyncratic AR states, fixed-theta lognormal mean-adjusted likelihood,
full instantaneous measurement R, proper canonical-coordinate quadratic prior.
D fixes lambda=0,kappa_g=0; full R/private dynamics remain free. D is NOT
no-sharing: it retains cross-name posterior noise-denoising. J adds persistent
common state; allh derive from the same law, not three free horizon heads.

Freeze tau=1 in canonical dimensionless coordinates. This is a declared default,
not selected from the synthetic stress tau2 or DEV outcomes. No tau/window/
architecture grid. Locations are past-only per-name mean(log positive valid RV).
Joint innovation likelihood counts each RV once per version/pass, not perh.
At a new cut refilter the same past under new theta; old issued quotes stay fixed.
Inside each block theta/pi remain frozen, FILTER STATE advances by past receipts.
Full chronological same-date batches only under DATED replay; unexpected late/
revised physical date is unsupported, not an out-of-sequence/smoother feature.

One diagonal BFGS from prior mode, then one full BFGS from the fixed spectral
past start. No extra seeds/restarts/second solver. Missing source rows are zero
ONLY in that initialization matrix, never imputed observations. Use validated
innovation-adjoint optimizer with the same original J and original forward-gradient
certificate. RTS is not silently substituted as a new training objective.

Options: BFGS, norm=infinity, gtol=1e-7, maxiter=2000, xrtol=0,
c1=1e-4,c2=0.9. Final original J/gradient backend agreement uses atol=2e-9,
rtol=2e-9; original free-gradient infinity norm must also meet1e-7.
Canonical sign gauge precedes the final certificate. Full candidate is selected
only when its original past J is STRICTLY below embedded D; exact tie→D.
Returned J may be best-found local; no global/local-minimum claim follows
from small gradient. Embedded D can be a stationary saddle in full coordinates.
Selecting a finite failed optimizer point is forbidden even if its J is lower.

## 3. Exact cuts, cache and cold/failure policy

18 branch-block fits, each shared by allh (54 delivery keys):
full:2015Q1,2015Q2,2015Q3,2015Q4,outer2016;
T2019:2015Q1–2017Q4 (all12quarters),outer2018.
Cut is the exact first day of that quarter/year; end its original final day.
No monthly re-estimation, rolling window choice or within-outer parameter update.
Both branches remain separate. Identical-prefix fits may be cached only after
proof of identical qualified past batches/quality/keys, initialization, location,
pi/options/tau/domain/cut and code; all18 branch records remain. Shared cut does
not authorize reuse after the branches' next different parameter version.

An active name at cut has>=22 positive valid past marks, finite location and
qualified weekday counts/pi. This is support convention, not a proof of model
identification. All17 enter the joint law if their locations exist; fewer than22
marks do not force a shared private parameter. Require>=9 active names and
all17 defined locations/clocks for a modeled cut. Otherwise COLD_NO_FIT:
J=D=existing as-issued own L_J, explicitly unfitted; all requests retained.
No fabricated common location/latent history or nominal convergence certificate.

Before any fit, source/history readiness over all54 keys must pass the old
3/4-full,9/12-T-quarter plus outer/all6 structure: SAME>=9 active names have
>=22 source-ready native queries per block. No forecast/Y/outer loss selection.
Structural cold blocks stay cold and cannot count as passed model support.
No new feature-rank gate is invented for this nonlinear process.

A diagonal failure prevents full training. Any maxiter/line-search/nonfinite/
factorization/backend-certificate/gradient failure marks the cut unusable and
stops this registered attempt before quality; preserve intent/trace/partial outputs.
No failed-point fallback, hidden floor, relaxing tolerance or replacement solver.
An execution resource interruption is recorded as such, not a scientific win.

## 4. Personal target integration and independent validation

pi_i,weekday is past complete-key Bernoulli ML on qualified coverage, fixed atcut.
Key law is conditionally independent of future risk innovations; this is a working
assumption, not a statement of actual market trading. Current unknown key is
excluded from the counter. T_i,h(s) is h-th personal key STRICTLY AFTER s.
Forward mean includes state posterior variance and future Q; no parameter-posterior
integration. One future mean17-vector/day is reused for all3h.

Use the validated log-count DP/no renormalization and uniform M_sup tail bound.
Both absolute and relative analytical truncation bounds<=1e-13 per output;
max_days=10000. Cap expiry/unrepresentable forecast is explicit STOP, never a
partial forecast. Tail certificate is distinguished from floating roundoff;
independent fixed-theta native/civil prediction parity uses abs AND rel<=1e-11.
There is no logshift/runtime scientific cap added to this absolute component.

Independent checks cover source/cohort/key clock, initialization, original J/grad,
convergence status, selected past-J rule and fixed-theta filter/arrival outputs.
Replaying a different nonconvex training implementation is NOT assumed to find
identical theta. Any difference is reported, not used to select a better model.
This validation does not establish global optimum or independently identical
training trajectory; that limitation remains visible in the model review.
No new private model is called optimal merely because a joint fit converged.

## 5. Frozen component qualification and scope of quality

After successful independent validation, SAME>=9 active names must have>=22
ready native cells with |log(J/D)|>1e-12 AND |log(J/L_J)|>1e-12. Preserve the
old3/4-full,9/12-T-quarter,outer/all6 support gates; query counts never select
runtime theta/branch. D selected by past J can legitimately give zero contrast
and fail qualification; no new restart then occurs.

Planned ledger: old84124 rules unchanged plus DYN842_D and DYN842_J =26×54
=1404 attempted early evaluations only upon actual quality release. Counter before
release must be the current frozen counter, not a number inferred from this draft.
B remains bookkeeping; candidate J must beat all23 non-B old rules AND D
by>1e-12 in M17 QLIKE. RMSE/MAE must be<=XP and L_J. Require at least9
names beating the same competitors, >=3/4 or9/12 quarters, outer=true for every
branch/h; all6 required for one fixed procedure. No target/metric/competitor drops.
No per-task outer winner selection; individualization of this component is its
private parameters, not a claim that one family is optimal across51 tasks.

This component qualification does not replace comparison with accepted H152,
composition of closed components, final targets, significance or OOS. Missing
H152 archive/clock compatibility remains distinct from component numerical
failure. No final/full/test2019/OOS/DM or component-retraining authority is granted.

## 6. Interpretation and review before any actual read

Lognormal likelihood may miscalibrate physical RV means under heavy-tail/mixed
emissions despite an exact gradient/Kalman filter. All-h propagation may be a
wrong restriction; one tau may over/under-shrink different tasks. These are stated
failure modes, not reasons to tune on known2018. Gamma/MEM is not a second candidate.
Fixed diagnostics: per-name/h mean errors, original target episodes, profile/scale
and linear/convex contributions versus D and prior own baselines, with shared
state versus private influence described without causal/economic identification.
No new bins, selectors, nominal p or diagnostic admission barrier.

Tau/optimizer/tail defaults above are reasonable reproducible starting choices,
not empirical optima. Pre-actual review must accept the conditional clock/baseline
scope and the declared bounded independent local-training verification. Only then
can root freeze one source/fit/issue purpose; this draft grants none.
