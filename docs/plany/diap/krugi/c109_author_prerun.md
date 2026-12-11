# C109 author: prepared RUN handoff, NOT AUTHORIZED

No command below has been executed. Actual109 quotes/pool counts/fits/R/V=0.
Only metadata changed after source freeze. Source commit and separate
explicit ROOT GO remain required. G1–G5 qualified; actual RUN not authorized.

Independent V3:63PASS/775.85s, genuine generated labels>=1000 -> all6
fits/actions/books, BOTH14 views/readers/compare and all6 cold-July cases.
Proof: /tmp/diap_c109_combined_proof_v3_20261211/proof.json
SHA256:6301ba56e2d5322eb30199590a52585ef6a8d2c3f619f56aa2808a60fd1ffe12.
Earlier V1/V2 FAIL outputs/proofs remain immutable. Root personal full
producer63PASS777.98s/exit0; root personally verified140code/12facts,
environment/card against V3/freeze and all live SHAs. Actual RUN uses
the explicitly selected ROOT proof, not V3:
/tmp/diap_c109_root_check_20261211/proof.json
SHA256:a84654bdcb80afa0ce892e2d517abb1c27ae70e33a69b334e39fc2f5a46d8dbc.
Tracked snapshot:docs/plany/diap/state/c109_parent_full_proof.json.

## Prepared author command AFTER commit and explicit GO

Working directory: /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap.
Replace FULL40_SOURCE_COMMIT_SHA with the actual40-character committed
source SHA supplied by root. The same full SHA is included in the GO
authorization token and consequently in both immutable provenances.
The placeholder command is deliberately not executable authorization.

```sh
python3 -u docs/plany/diap/krugi/c109_reproduce.py run \
  --out data/run/diap_c109_author_01 \
  --parent-go ROOT_GO_C109_FULL40_SOURCE_COMMIT_SHA \
  --synthetic-proof /tmp/diap_c109_root_check_20261211/proof.json \
  > /tmp/diap_c109_author_01.log 2>&1
```

Output must be fresh; RunStore refuses an existing out. Log must also be
fresh, never truncate a prior log. No neighbors, ablations or extra calls.
The root proof path/SHA above is fixed by explicit parent instruction.
Independent role starts first; author still waits for its separate GO.

## Fixed inventory and scope

Exactly8 callbacks in order:control_S5,control_S6,S5-1,S5-2,S5-3,
S6-1,S6-2,S6-3. Six candidate primary views plus4 fixed views percontrol:
original_unmasked_standard,original_cut_standard,normalized_cut_standard,
normalized_cut_fullraw PRIMARY. Total14 money views, size1, no selection
of a control view by results. R policy years exactly2015..2021, result
window2015-01-01..2021-12-30; bounded source through2021-12-30 with2014
warmup, actual2014flat. Fixed17 names, no2022+ reader or V producer.

Own CSV accounting is automatic:
docs/plany/diap/cel/prosmotry_c109_S5.csv and prosmotry_c109_S6.csv.
Each receives4 START rows:one control callback plus3centres,8 total;
four control views are not four callback STARTs. Each row has attempt_id,
run_id,provenance_sha256. Error/interrupt keeps its START counted and
propagates; do not retry into the same out or call it SUCCESS.

## Required durable evidence

Top out:provenance.json,lifecycle.jsonl,result.json,completion.json for
BOOT. selected/ has its own same4 files and exactly8 START plus8 terminal
SUCCESS on a completed run; RUN_SUCCESS only after finish source check.
Each callback folder has START.json,manifest.json,14 views collectively,
or failure.json with exception/trace and saved file SHAs on failure.
Selected provenance is saved before callbacks; no whole raw-file hashes.

selected/sources/ plus SOURCE_SNAPSHOTS bind all combined code/tests,
12 contracts/facts, exact goals CSV bytes/values, source SHA inventory,
environment and synthetic proof/ROOT GO. selected provenance binds full,
standard,original selected arrays/schema/index/order/values, calendar and
rate schemas/names/values, IRAO unit actions and corrected/base rate views.
Original control rates remain original; normalized/new views corrected.

Every money view saves positions/events/trades/ledger/dni/rate,
best5_ranking,best5_selected,best5_reduced_days,source_calendar;
rate-view nominal/calendar evidence and selected-array proof are included.
Each candidate additionally saves opportunities,paper_campaigns,
paper_days,paper_ledger,model_fits,model_models,model_selected,model_trace,
ridge_moments,model_predictions,ranks,campaigns,decisions,states.
Metadata distinguishes states,actual requests and trained heads, and
persists exact selected IDs/end/purge/weights/bins/models/cutoff snapshots.
No-fit/unfinished labels stay visible. Full6+9 metrics,7 years,R1/R2,
mera/deviations,W5/count and primary_screen are saved per fixed view.

## Saved-only commands AFTER a complete run

```sh
python3 docs/plany/diap/krugi/c109_reproduce.py verify \
  --out data/run/diap_c109_author_01 \
  > /tmp/diap_c109_author_01_saved_check.log 2>&1
```

After the separately authorized independent output exists:

```sh
python3 docs/plany/diap/krugi/c109_reproduce.py compare \
  --author data/run/diap_c109_author_01 \
  --independent data/run/diap_c109_independent_01 \
  > /tmp/diap_c109_both_saved_compare.log 2>&1
```

verify is a saved-input definition/arithmetic and money audit, without
ETL/fit/strategy/E replay or repair. It checks full inventories/SHAs,
teacher/U/features,phase/purge/model arithmetic/predictions/snapshots,
actions and saved financial metrics. Optimal alternate-split selection
is evidenced by independent full fake fit; saved audit checks chosen
nodes rather than performing a hidden fit/search. compare is saved-only;
both role semantic verifiers must independently PASS before comparison
is treated as scientific verification. These commands do not update CSVs.
