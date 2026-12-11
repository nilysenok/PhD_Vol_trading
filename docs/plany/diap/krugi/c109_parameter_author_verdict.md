# C109 parameter publisher: read-only author plan

Status: bounded publisher fix implemented under explicit ROOT FIX WINDOW;
targeted14PASS1.03s. Full CURRENT root fake proof/postcheck still pending.
Governing task:C109_PARAMETER_POSTCHECK_20261211.md@21203fdbf.
Original strict comparison remains FAIL. No fit/ETL/R called here;
original outputs/logs/proofs/source snapshots remain immutable.

Named cause is limited to author campaigns.parameter float64 after
sparse populated/empty ticker concat. The documented150000.0 values
are exactly representable; this is a bounded type/schema defect.
No assertion of full artifact semantic equivalence is made by this plan.

## Implemented minimal source fix after RED and explicit root window

Only c109_persistence.py. Added local parameter_column validator and
applied it to a copy BEFORE delegating to frozen base_persisted. Existing
c109_pipeline.execution_tables already calls this same persisted API
for each ticker part AND for the final concat, so both boundaries are
covered without modifying pipeline, execution, readers or shared107.

Parameter output is pandas nullable Int64, including an empty column.
Keep every field, row, order, index and mathematical value. No change
to parameter units, admission thresholds, fit IDs, models, actions or
money. Do not apply this conversion to arbitrary-precision model/trace
integers; their existing decimal-string serialization remains intact.

Accepted inputs: native integer values within signed int64;
finite integral binary64 values in safe exact range, including150000.0;
None/pd.NA only as explicit nullable missing values. Reject booleans
BEFORE any generic scalar coercion; reject strings, fractions, NaN,
infinities, fractional floats, out-of-int64 integers. Additional
binary64 safety guard rejects abs(value)>2^53-1 rather than trusting an
already rounded large float. Checker agreed missing only None/pd.NA;
numeric NaN is rejected. Fixed publisher source is frozen again:
SHA256 fe7240bdac1e86f5faaa4d295979a0b7a98d5342d0df00179e8c12600fb10581.

## Qualification sequence

Checker supplied named RED12FAIL/2PASS1.19s on previous frozen source for sparse17ticker
execution->publication->Parquet, plus all-empty/multiple-empty and
invalid-value negatives. Root separately opened the single-file fix
window after checking this file is outside the live C110135bindings.
Author implemented only agreed validator. Personal targeted CHECK:
/usr/bin/python3 -m pytest tests/diap/test_postcheck_c109_parameter.py -q
->14PASS1.03s,exit0. No fit/ETL invoked, author tests unchanged.
Checker reviews/tests it; root alone
runs one full current fake producer with before/after hashes. No author
duplicate full wave and no actual financial rerun.

The separate canonical-view original-artifact audit is a checker-owned
design under fresh review. It must not be implemented through a global
monkeypatch or a weakened author reader. A type-change certificate must
bind original file SHA, rows/IDs and integer authorities while every
other original byte/artifact and full semantic audit remain unchanged.
Original schema FAIL is never renamed PASS; a bounded equivalent-content
postcheck, if approved and qualified, is reported separately.
