# C109 independent actual R — metadata handoff

NOT EXECUTED. R remains DENIED. Root personal full CHECK session82428
finished PASS; root verified140code/12facts/environment/card against V3
and freeze. Root commits unchanged source, then explicitly issues GO using
the full40-character implementation commit. This document grants no GO.
No additional checks or R were run to prepare this handoff.

Working directory: /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap.
Fresh exclusive output: data/run/diap_c109_independent_01.
Proof: /tmp/diap_c109_root_check_20261211/proof.json AFTER its PASS.
Use literal ROOT_GO_C109_ followed by root's full40hex implementation
commit; replace the placeholder below. No new proof/GO JSON flow.

Independent finishes and preserves output before author actual run.
Source is fixed17, bounded2014…2021-12-30; policy R2015…2021 explicit.
No actual2022+, V, holdout or future-period producer is authorized.
2014 supplies past labels/features; actual2014 positions stay flat.

## Accounting: exactly4+4 START rows

Two append-only CSV paths (relative to worktree):

- docs/plany/diap/cel/prosmotry_c109_independent_S5.csv
  adds control_S5, S5-1, S5-2, S5-3: four rows.
- docs/plany/diap/cel/prosmotry_c109_independent_S6.csv
  adds control_S6, S6-1, S6-2, S6-3: four rows.

These are eight callbacks, not fourteen CSV attempts. Each control
callback saves four fixed money views; six centres save primary each:
2×4+6=14 views. Control PRIMARY=normalized_cut_fullraw.

Exact eight CSV fields, in order:
```text
n,opisanie_ili_pravilo,R_sharpe_ew,R1_sharpe_ew,R2_sharpe_ew,R_dohodnost_pct,R_prosadka_pct,R_dolya_pribylnyh_dnej_pct
```
On each durable callback START, append n and description; the six metric
cells start blank. Description is C109 <name>; START; size=1;
parameter=<value>; attempt_id=<id>; run_id=<id>;
provenance_sha256=<sha>. Control adds4fixedviews/PRIMARY annotation.
M1 parameter730 calendar days; M2 parameter0 utility ticks;
M3 parameter150000 return ticks; controls parameter=fixed size1.
Existing name adds explicit повтор просмотра. No CSV row before START.
Author later uses its separate prosmotry_c109_S5.csv and
prosmotry_c109_S6.csv, also4+4; own CSVs are not reused by author.

## Future commands — root GO required

```sh
/usr/bin/python3 docs/plany/diap/krugi/c109_independent_run.py run \
  --out data/run/diap_c109_independent_01 \
  --parent-go ROOT_GO_C109_REPLACE_WITH_FULL40HEX_IMPLEMENTATION_COMMIT \
  --synthetic-proof /tmp/diap_c109_root_check_20261211/proof.json
/usr/bin/python3 docs/plany/diap/krugi/c109_independent_run.py verify \
  --out data/run/diap_c109_independent_01
/usr/bin/python3 docs/plany/diap/krugi/c109_reproduce.py verify \
  --out data/run/diap_c109_independent_01
```

BOOT lifecycle.jsonl starts before bounded ETL. Selected stage lives
under data/run/diap_c109_independent_01/selected, with provenance.json,
lifecycle.jsonl, immutable source/authorization snapshots and each
attempt's manifest/Parquet artifacts. Eight START→SUCCESS callbacks
then selected RUN_SUCCESS/completion.json/result.json; BOOT completes
after selected. Source/input/proof rechecked before success. Exception
or SIGTERM preserves RUN_ERROR/incomplete evidence; never overwrite or
resume by repairing the old output. RunStore creates output exclusively.

After independent is complete, author may separately run its explicitly
authorized fresh data/run/diap_c109_author_01 using the same root proof
and full40hex GO token. Both saved readers must verify each role.
Matching remains saved-only, with no new ETL/fit/strategy:
```sh
/usr/bin/python3 docs/plany/diap/krugi/c109_independent_run.py verify \
  --out data/run/diap_c109_author_01
/usr/bin/python3 docs/plany/diap/krugi/c109_reproduce.py verify \
  --out data/run/diap_c109_author_01
/usr/bin/python3 docs/plany/diap/krugi/c109_independent_run.py compare \
  --out data/run/diap_c109_independent_01 \
  --author data/run/diap_c109_author_01
/usr/bin/python3 docs/plany/diap/krugi/c109_reproduce.py compare \
  --independent data/run/diap_c109_independent_01 \
  --author data/run/diap_c109_author_01
```

Required final saved evidence: eight callbacks/fourteen full-schema
money views, complete fit/no-fit/cold/head requests, selected IDs,
weights/bins/exact models/predictions, source clocks/papers/U/books,
actions/fills/snapshots and full6+9/year/AUX/W5. Compare model/action
identities and238 arrays; report money error. No omitted/foreign IDs,
no hidden data reads or fits in verify/compare. Root assesses saved
results and ledger accounting; no threshold changes or historical retry.
