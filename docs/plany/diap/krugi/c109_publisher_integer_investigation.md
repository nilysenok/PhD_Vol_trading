# C109 actual saved integer-schema FAIL

Named cause: AUTHOR M3 campaigns.parameter is float64 after sparse
per-ticker publication; own strict evidence reader correctly rejects it.
It is not a model JSON integer failure. Error wording is misleading.
No source/OUT repairs, fit/ETL/R, fullverify or raw-market/V reads here.
Only saved manifests and integer/model/selected/action evidence read.

## Exact existing failure

Root compare78727: own CLI compare→own verify(OWN)→own verify(AUTHOR)
→verify_candidate→_integer_schema→exact. Comparison has not completed.
_integer_schema scans declared bounded integer columns in evidence;
exact() emits generic 'model JSON integer changed/coerced' for any such
non-Integral value. Failure occurs before candidate teacher/model replay.
FAIL log /tmp/diap_c109_parent_crossrole_compare.log SHA:
f568000d8ae6dd4c9ebc7ec722aba2b7d3775839f511989ed1d1b6aecefeeb36.
Root retains/copies original log separately; no new copy owned here.

AUTHOR OUT data/run/diap_c109_author_01/selected:

| Centre | Attempt | Table/field | Rows with wrong type |
|---|---|---|---:|
| S5-3 | 90b766e57d3243b896d724d7c19f937c | campaigns.parameter | 164 |
| S6-3 | 2841f46536364020a04cb8324d234f74 | campaigns.parameter | 1020 |

Paths are <centre>_<attempt>/primary/campaigns.parquet. First row in
each: float64/Python float150000.0, exact integer value150000 (18bits).
This value is binary64-exact, so this witness establishes a type/schema
defect, not numerical rounding or altered learned/trading values.
First campaign entry2015-07-03 12:00, fit_cutoff2015-07-01, year2015,
group0, headreturn. Respective model IDs:
S5-3 d9450e952d1957f80c665cad6a8715dc25a648e2ead2d7aff81e86fd213ed273
S6-3 3538c3dd18b99752dcb2ab90c43c6588d5351ef0da7dd79dec17bfeafa637e22.

Opps.parameter and model_fits.parameter are int64/150000; manifest
metadata.parameter is raw JSON int150000. Parameter is absent from the
ridge model_json. Its n/lam/matrix integers decode as int, coefficients
as canonical fraction strings. No JSON float is implicated by this FAIL.
Own actual campaigns omit this optional copied parameter column and
therefore do not expose this exact publisher path.

Bounded integer-column scan of allowed candidate evidence found only
these two float columns (positions/raw-market columns were not read).
It is not a complete semantic audit or proof that no other defect exists.

## Static publication mechanism and evidence reconciliation

c109_pipeline.opportunities writes integer parameter_for(...).
c109_execution.opportunity copies row into pending item; opening copies
item into campaign. single_ticker constructs per-ticker DataFrames.
c109_pipeline.execution_tables concatenates nonempty campaign frames
with empty ticker frames. Its persisted() calls occur both before and
after concat, but c109_persistence.persisted delegates to frozen107 and
adds only group/U/age_bucket/stage/feature/boundary. Neither list includes
parameter; float64 after concat is retained rather than integer-typed.

Saved actual S5-3 has campaigns for13/17 tickers; empty LSRG/MTLR/OGKB/
SBER. S6-3 has15/17; empty HYDR/MTLR. Saved V3 fake AUTHOR positive has
campaigns for17/17 in both M3 centres and int64 parameter150000.
Thus source plus existing artifacts identify the sparse empty/nonempty
concat path; no pre-concat runtime snapshot was saved. No new synthetic
probe was executed to reconstruct that intermediate.

V3 BOTH positive PASS is consistent: all17 fake tickers populated,
unlike these actual sparse campaigns. Direct schema preflight covers
model/selected/trace/moments and phases, not execution campaign concat.
The huge W2^80/target10^30 qualification covers exact model arithmetic
and flat trace strings, not optional bounded campaign parameters.
Lossless actual AUTHOR S5-1 witness: model5bde2699ab0448ae4e73b800c5a0ed9
dac50d38c4598bed199628122f66c7c47/headreturn/stage0/pathL gain_numerator
22032804375744249455 (65bits) is JSON int and flat decimal str with exact
equality. This distinguishes the bounded-field publication defect from
the previously investigated arbitrary-int rounding hazard.

Author reader AUTHOR PASS does not contradict own rejection: author
saved action/campaign audit checks required entry/exit/barrier/snapshot
fields but not this extra copied campaigns.parameter dtype. Own checker
declares parameter integer wherever present. Do not relax exact().

## C110 and proposed separate repair qualification

Current C110 author/own publisher files use their own frame encoders
(c110_persistence and c110_independent_persist) with explicit nullable
index columns; no C109 persistence or frozen107 persisted import was
found in C110 source. This specific shared-helper exposure is absent.
This is bounded static dependency evidence, not a C110 runtime guarantee.
Do not edit C107/C110 or change C110 frozen proof on this investigation.

Proposed RED, not executed: genuine sparse execution publication with
17 ticker outputs, at least one populated campaign and one empty ticker
frame, parameter150000; Parquet readback must retain Integral and both
readers accept. Include multiple-empty and all-empty variants, plus
fractional/nonfinite/bool/out-of-int64 parameter negatives. Existing
actual compare FAIL is already retained RED; do not rerun fullverify.

Proposed minimal fix, not implemented: add C109-specific bounded
parameter normalization/validation in author publication, including
post-concat boundary. Keep canonical integer units and exact reader;
no parameter/threshold/fit/action changes, no frozen107 helper changes.

Separate postcheck sheet should bind named fix/source closure, execute
the sparse RED before/after, full fake matrix and root personal CHECK.
Original actual outputs/logs remain immutable and original comparison
remains FAIL. Any saved-only derivative publication or additional actual
postcheck requires root's explicit separate decision/provenance; this
report authorizes no OUT rewrite, historical repeat or verification bypass.
