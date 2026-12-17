# Canonical Cboe DEV CLOSE validation: preparation before numeric grant

Scope CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1. Two existing official fixed snapshots,
not new requests or ALFRED repair. INPUTS.json freezes metadata-only body/record
hashes, completed literal metadata audit, discovery/ticker bridge and scope decision.
No price was parsed during this input freeze. Raw complete static artifacts remain
private; their post2018 numerical tails and non-CLOSE OHLC fields stay opaque.

## Exact numerical domain

Only CLOSE on source dates2014-01-01..2018-12-31 may be parsed. Both loaded bodySHA
and metadata chains must match before either price parser starts. Header and all
DEV dates must equal the already inspected DATE/OHLC metadata. No skipped source
row: every DEV date receives a typed CloseRow, and dates/hash/count must match the
metadata audit. Pre2014 prices are not split/decoded; at the first date after2018
stop before splitting any price field or iterating the remaining tail.

CLOSE syntax is an ASCII signed decimal/scientific literal. Trim ASCII space/tab
for interpretation but preserve the exact raw field SHA. Decimal parsing is exact;
no float/rounding/rescaling/clipping/interpolation. Fixed missing tokens after trim
are empty, '.', 'NA', 'N/A'. They remain SOURCE_MISSING, never zero. NaN/Inf are
INVALID_NONFINITE, malformed other tokens INVALID_TOKEN. Finite zero/negative are
FINITE_NONPOSITIVE, retaining value internally and distinct from missing. Only
POSITIVE_FINITE is eligible for a later positive-source feature; no log/ratio here.

Report all statuses/coverage/domain flags, not first-failure-only or silent drops.
source_validation_completed means execution completed; numeric_domain_ok and
all_rows_positive_finite are separate per-series facts. Completion never grants
source-model authority, including if either domain flag is false. No admission
threshold or optimal missing/age rule is selected from values or model scores.

## Fixed dated-source replay and clock

Civil query dates are2014-01-01..2018-12-31. Select each series' latest PRESENT
canonical row with observation t<=s−2calendar days, regardless of its value status.
If that row is missing/nonpositive/invalid, retain that status and make it unusable;
do not backfill an older positive close. No earlier row gives NO_CANONICAL_ROW.
NO_CANONICAL_ROW means no earlier row within the registered parsed DEV window,
not absence of pre2014 source history. Those prices are outside this grant.
Nonexistent source dates are not fabricated or labeled known market closures.

Pairs require both latest rows positive finite and exactly the same observation
date. Otherwise PAIR_SOURCE_UNUSABLE or PAIR_NOT_ALIGNED; do not silently search
for an older common date. Preserve individual date/age/status. Public calendar
contains only these metadata, never prices. The state/pair helpers are pure
validation functions, not an admitted production or2019+ source API; actual runner
queries only2014–18. No model is fit or called.

available_from is explicitly CANONICAL_DATED_REPLAY_ASSUMPTION: end of Moscow day
t+1, strictly before00:00cut and09:00issue on t+2. The same t<=s−2 predicate applies
to fit cutoff and issue. Historical Moscow offsets are handled by ZoneInfo. This
is an ordinal canonical benchmark clock, not a physical ingestion timestamp or
correction-delay bound. Current EOD may revise and is not certified first print.

For every actual DEV civil query/source test equality against physically removed
future rows and changed future values; require unchanged selected row/value/status.
Check strict source-clock/cut/issue ordering on each selected row. These tests are
within a fixed canonical version; they do not prove revision-vintage invariance.
A later snapshot cannot silently replace old issues/teachers; it needs new review.

## Purpose grant, immutable output and commands

Before actual CLOSE reads: independent static/pure review, committed exact code/
PLAN/INPUTS/upstream metadata/review, then separate root ROOT_DEV_VALUE_GRANT.json.
It must be the exact nonsymlink local path and byte-equal HEAD. root_commit binds
ancestor preparation bytes. Scope CBOE_CANONICAL_DATED_CLOSE_DEV_VALUE_VALIDATION_ONLY;
DEV_CLOSE_validation_authorized true; field CLOSE; fixed pair/prefix; network,
source_model and predictor flags false. Prior network permission is not reused.
Guard precedes body reads/price parsing; no CLI/env bypass. Existing actual output
prevents rerun/overwrite. Raw full bodies remain ignored/private and unchanged.

Actual output ACTUAL_DEV_SOURCE_VALIDATION.json contains status counts, per-row
raw/canonical hashes, source date/age pairing and counterfactual checks. No actual
price literals, other OHLC,2019+/OOS, Russian targets, components, forecasts,
quality metrics or model coefficients are read/emitted. No new HTTP.

Pure CHECK (artificial only):
`python3 -W error -m docs.plany.gibrid.source_cboe_dated_close_dev.synthetic`

Root execution after separate seal/grant:
`python3 -W error -m docs.plany.gibrid.source_cboe_dated_close_dev.runner --DEV-value-grant docs/plany/gibrid/source_cboe_dated_close_dev/ROOT_DEV_VALUE_GRANT.json`

The VXV→VIX3M18September2017 bridge, live2013 evidence and VIX6October2014 method
change remain documented. Current canonical history is not proof of unchanged
historical methods or first-published values. ALFRED whole-bank/forensic tests
remain FALSE. Metadata/DEV value validation does not open a predictive card, final
source scope, learner, quality or composition; those remain separate decisions.
