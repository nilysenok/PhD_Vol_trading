# LATE843_DRAFT: matched current-date state refresh

Filename-only reservation search found no `krug843`, `prospective_843` or existing
`dynamic_joint_late` namespace before this work. This is a draft pending root scope;
no K-card registration, source grant, actual parameter/output reads or quality run.

## Один contrast, та же архитектура

[Row-date audit](../individualization_20261217/DYN_ROWDATE_INFORMATION_AUDIT.md)
establishes that DYN842 STATE9 uses raw dates<origin even when held to conditional LATE.
Closed K14/H152 use some current-row inputs. Proposed single main component is
DYN842_J's SAME frozen cut θ and π, refreshed by the current-origin raw RV batch.
The comparator is that same component's HELD9 output, with original origin/h/target.
No new fit, transition law, memory parameter, source series or hyperparameter search.
DYN_D and other frozen strong controls keep their existing identities; a new LATE_D
candidate is not introduced by this draft. Frozen842 files/results are unchanged.

This is an information-policy experiment, NOT a new architecture and NOT proof that
all H152 information is matched. Current-RV refresh does not add H152's RVI/other inputs.
H1522016/T2019-validation availability/phase limitations remain as documented.

## Conditional clock, не STATE9(origin+1)

Row origin is t. Query phase τ_t is AFTER_ALL_CURRENT_DATE_INPUTS, conditional on
qualified RV_t being available and future point Y still unknown. No historical machine
receipt/first-print claim, no assertion τ_t=18:00 or09(t). For a real09(t) policy current
RV_t remains forbidden. Any separately declared strict09 task is not fulfilled here.

Fit parameters/π still use raw<cut with their original immutable versions. A strict-past
posterior at d<t is propagated to t and updated ONCE by qualified t-date measurements.
Missing/invalid/zero marks follow the frozen positive-valid filter's typed rules;
they are not fabricated positive RV. Empty batch means no current measurements,
not known absence of today's personal key. Past invalid keys/ordinals are not compressed.

The state is now (m_t,P_t). For any future civil u>t propagate u−t steps. The first
personal target remains the first key STRICTLY AFTER t; observed RV_t is not key1.
Native origin/h/date labels and masks remain exactly original. π is not refit after
observing today's key. No target dates/presence from the future enter arrival integration.
Shifting to STATE9(t+1) would move the counter and is explicitly not implemented.

## Lean isolated pure code

New namespace `models_v2/gl3v/gibrid/dynamic_joint_late/`:

- `adapter.issue`: accepts supplied fixed parameters/π, strict-past posterior and one
  current batch, calls unchanged Gaussian filter, then new origin-current integrator.
- `current_batch`: selects date=t metadata from supplied dated rows without inspecting
  future values. It is not a source reader or availability proof.
- `integrate_current`: reuses unchanged future DP step and tail math; unlike frozen
  STATE9 entrypoint it starts from state_day=t. Future loop starts day=t+1, counts0.
  Same absolute/relative tail controls are explicit caller arguments; resource failure
  raises STOP, no renormalized/partial forecast. No new defaults or selected HP.

Frozen842 `arrival.integrate` correctly rejects current-day state and is not patched.
A separate small loop is needed because changing its guard alone would silently alter
STATE9's contract. This prospective code is source_adapter=False, fit_run=False.

## Pure result and next boundary

`python3 -W error -m models_v2.gl3v.gibrid.dynamic_joint_late.synthetic` — PASS;
py_compile PASS. All parameters, values and dates are manufactured.

- No current measurements: semigroup propagation through t gives LATE==HELD9 at the
  SAME t, including random π within existing tail tolerances.
- Supplied t measurements change posterior/forecast. Separate point propagation
  at deterministic π checks h transitions from m_t, versus t−d+h from m_d.
- Today's two observed keys do not increment h; deterministic future h22 ends t+22.
- Future-date poison values do not enter current batch. Duplicate current measurement,
  current-as-strict-past input and uncertified resource truncation fail explicitly.

No numerical estimates/forecasts/source values were opened. No new attempt counter.
Actual stage requires root registration/review of exact θ/π bindings, current-date
source/quality availability and preserved native delivery. It is not authorized by
this draft. Gains, if any, would identify useful current-RV information under this
fixed model; misspecified lognormal filtering can still harm ordinary point-mean loss.
