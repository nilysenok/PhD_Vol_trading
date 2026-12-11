# C107 bounded publication audit

Only existing author/independent selected candidate primary model_trees.parquet
and model_years.parquet. No prices/markets/fit/book/fullverify/source changes.
Output krugi/c107_model_integer_audit.md and state/c107_model_integer_audit.json.

G1 CHECK exact6candidate files/role, raw tableSHA, model_json SHA vs years.
EXPECT42annual records/role, nofit2015 records treated separately.
PASS: exact24 permitted parquet files,42annual records/role;36valid+6nofit
each. Valid model_json textSHA matches model_years.model_sha256; nofit
JSON null and no modelSHA. Raw parquet SHA recorded in JSON evidence.
G2 CHECK parse declared integer fields inclf0/leaf/residual/gain numerators/
denominators/count/stage/membership, exact arbitrary-int JSON roundtrip.
EXPECT no float coercion in model JSON; legitimate float metadata ignored.
PASS: author51558/independent59232 declared dictionary integer fields;
1916fields>=2^63 perrole,max82bits,all Python int after JSONparse.
Membership/train prediction list elements also typechecked. Integer JSON
roundtrip lossless; no coercion failures. Counts differ because own trace
also stores duplicate sum field. No financial/full-role conclusion.
Evidence state/c107_model_integer_audit.json SHA
e8c13ad7fa65c657ca556b9293e898f9ced1d3cd85ea5d5e037892af8f923e5e.
No source107 writes, markets/fit/book/fullverify calls. G1–G2 closed2/2.
