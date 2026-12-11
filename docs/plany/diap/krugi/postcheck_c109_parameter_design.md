# C109 parameter postcheck — stage1 design for fresh review

PENDING root/fresh architecture approval; adapter implementation0.
Only new sparse regression and this design exist on checker side.
Checker did not change old140 source/tests or C110135. Root subsequently
opened a separate author-only publisher fix window; original own/author
OUT/source snapshots/lifecycle/FAIL remain unchanged.
CLAUDE/polnota/task21203fdbf read completely; KANON_EXPRESS absent.

## Observed RED and publisher boundary

New tests/diap/test_postcheck_c109_parameter.py executes17 generated
ticker arrays with supplied predict-only constant ridge snapshots,
existing c109_execution.execute→c109_pipeline.execution_tables→Parquet.
It does not train a model or assert support/fit qualification. Fit and
ETL entrypoints are patched to raise if called.
Command: /usr/bin/python3 -m pytest tests/diap/test_postcheck_c109_parameter.py -q
Result exit1,12FAIL/2PASS1.19s. Populated13/16 (multiple/one empty) fail
integer schema;0/17 pass. Fractional/NaN/inf/bool/string/out-int64/
unsafe-float negatives fail rejection; nullable safe-float readback fails.
Log /tmp/diap_c109_parameter_stage1_RED_20261211.log SHA:
a33487f620472af83fd07ceacb80e24cc2e499a106f5fe403cb7592c92fed589.
This RED is retained; no xfail, broad exception suppression or fix here.
Author proposed C109-local strict parameter typing before base_persisted,
therefore both existing preconcat and final postconcat calls apply it.
Only None/pd.NA are nullable missing; numeric NaN is rejected. Integer
bounds int64; floats finite/integral/abs<=2^53-1, no bool/string coercion.
Root fix window is separate; no shared107 or C110 helper change.

## One canonical-view adapter, narrow allowed change

Proposed new postcheck_c109_parameter*.py modules, not yet implemented.
Input is original immutable own/author OUT plus exact frozen-source,
fact/proof/environment bindings. Generic artifact integrity reads ORIGINAL
bytes first. Adapter receives already integrity-verified tables in memory.
It never produces a replacement Parquet, manifest, lifecycle or RUN_SUCCESS.

Allowlist: AUTHOR S5-3/S6-3 primary campaigns.parameter, and only this
field. Other roles/centres/columns remain untouched and must pass their
original strict schemas. Existing integer values pass unchanged. The
known float64 field is eligible only if each non-null value is finite,
integral, binary64-exact, abs<=2^53-1, and exactly equals every independent
integer authority below. No tolerance, numeric strings, bool, missing,
fractional/nonfinite or unsafe large floats. No drop/insert/reorder rows
or fields; no model, price, position, money, date/ID or action conversion.
Own campaigns lacks this optional parameter column: do not fabricate it.
AUTHOR affected nonempty campaigns must contain it; missing is FAIL.

For each campaign use unique(ticker,campaign), sample_id and model_id/
fit_cutoff/group joins. Reject duplicates/foreign or ambiguous keys.
Authorities, each itself strict integer with original artifact SHA:

1. Original archived C109 rule parameter_for(name, metadata.parameter),
   registered explicit integer units and bound card/facts.
2. Original manifest metadata.parameter, raw JSON integer (not bool).
3. Unique original opportunity at sample_id+ticker+signal_bar/time;
   original opportunities.parameter must be Integral, not converted.
4. Unique original model_fits row at campaign model_id/fit_cutoff/group;
   model_fits.parameter must be Integral and agree with rule/manifest.

Model year alone is insufficient. Verify exact source identities and
entry-year/July snapshots through all original semantic functions later.
If all authorities agree on integer p, require float(int(x))==x and
int(x)==p, then replace only that in-memory column with int64. Empty
tables invent no rows. Preserve all original indexes/order/other fields.

Certificate records original OUT/run/attempt/view/table path+SHA/rows,
full schema, per-row identities, old float.hex/repr/type, new integer,
all authority paths/SHA/key/type/value, allowed changed column, unchanged
other-field content proof, source/fact/environment bindings and new
postcheck source SHA. Hash both the raw table and canonical logical
table. No claim that canonical logical hash equals original byte hash.
Outcome labels: ORIGINAL_STRICT_FAIL_KNOWN_TYPE and, only after full
checks, CANONICAL_CONTENT_PASS. Never ORIGINAL_SCHEMA_PASS/RUN_SUCCESS.

## Existing API inventory — no public injection switch

Both public verify/compare CLIs load their own tables and have no
already_verified, table-provider or canonical-view option. Do not patch
their globals or replace artifact metadata to trick original integrity.
Use explicit new pure orchestration around existing table-taking leaves.

| Existing function | Input/output boundary |
|---|---|
| c104_artifacts.verify(root) | original BOOT/selected integrity |
| c104_artifacts.verify_table(root,record) | original SHA/schema checked table |
| c104_reproduce.verify_production(root,checked) | original8/14/result inventory |
| c109_independent_stage._input_boundary(provenance,root) | original snapshots/auth/rate declarations |
| c109_independent_stage._selected_inputs(tables,metadata) | full original array/calendar/rate proof |
| c109_independent_saved_money.verify_money(tables,metrics,strategy,metadata,candidate) | own full6+9/year/AUX/W5 |
| c109_independent_saved.verify_candidate(tables,name,policy_years=...,source_end=...) | own complete teacher/features/model/action/strict schema |
| c109_saved.source_proof(root,provenance,events,require_real) | original source/facts/GO/proof/environment/rate action proof |
| c109_saved.input_arrays(tables,view,real),clock_inventory(tables) | author full input17/year/clock inventory |
| c109_saved_features.verify_features(tables,view,cache) | original source-derived X/bins/clock |
| c109_saved_teacher.verify_teacher(tables,name) | original paper/full-day teacher/U |
| c109_saved_models.verify_schedule(tables,name,years,parameter,ablation) | bundles, all selected/model arithmetic |
| c109_saved_predictions.verify_predictions(tables,bundles,name,parameter,ablation) | full forecasts |
| c109_saved_actions.verify_actions(tables,forecasts) | full decisions/campaigns/fills/dense states |
| c109_saved.money_auxiliary(tables,metrics) | author nine auxiliary metrics |
| c105_savedrates.verify_rate_view(root,view,expected,provenance,actions) | original four-rate evidence |
| c109_independent_compare._candidate(a,b) | model IDs/selected/predictions exact comparison |
| c109_independent_saved_money.compare_frame(a,b,keys,fields,exact=...) | own key/schema checks, exact/2e-12 money |
| c109_compare.compare_primary(ar,av,br,bv) | wider table matching, disk loader: not directly injectable |
| c109_compare.models_equal(a,b) | exact scientific tree/coefficient model payloads |

The new orchestration must mirror EVERY outer check in existing own
stage.verify and author verify_production/candidate_semantics:8/14role/
views/result inventory, all required tables, policy2015..21/sourcecut,
request/head counters, saved primary conditions, full all-view input
proof, route proof, money and rate validation. Calling only the listed
candidate leaves and omitting outer checks would be an invalid bypass.
Author generic money inventory also includes c104_artifacts integrity
and saved-book verification; retain its full original path before adapter.
No recalculated signals/positions, execute, fit, ETL or external loaders.

## Original source proof after publisher fix

Important integration constraint: c109_saved.source_proof compares all
current qualified source/fact SHA at its module ROOT with executed
snapshots; publisher fix changes c109_persistence.py. Feeding changed
live source to original source_proof must FAIL, not be exempted.

Proposed solution for review: separate clean subprocess imports original
140/12 qualified context reconstructed from SHA-verified ORIGINAL source
snapshots, preserving relative paths under a new read-only source-only
mirror. No original data/lifecycle copy; original OUT passed separately.
Original combined_sources/contracts/source_proof run unchanged against
that mirror, so live-byte check still means exact original qualified
bytes. Bind all mirror hashes and original root proof/environment.
Reject missing/foreign/archive path traversal, duplicate module names,
unexpected sys.path source resolution or mixed live/archive modules.
No bytecode writes to mirror. New postcheck modules live in a separate
qualified overlay and may not override original module names. New helper
proof binds overlay and mirror before/after. This is a proposed source
loading architecture, not implemented or independently approved yet.

All original semantics above run in this pinned context on original
loaded tables or the one certified in-memory campaign-column view.
Do not invoke original whole verify that reloads the float table and
then suppress its failure. Preserve original strict rejection as an
explicit separate regression; exact() itself stays unchanged.

## Full comparison and evidence retention

New table-taking comparison must retain both existing comparators'
complete work:14 money views,238 position arrays exactly, own fullmetric
schema and2e-12 tolerance; author wider paper/day/ledger/opportunity/
model_fits/selected/trace/moments/prediction/campaign/decision/state
inventory, scientific models exact and W5 full/reduced tables. Existing
source can be transcribed into new explicit orchestration with a checked
table provider; no monkeypatching old compare/table/global functions.
Only campaigns.parameter is canonicalized; no weaker comparison chosen
to avoid a failure. All comparisons consume the same certified views.

Original integrity/table byte hashes and canonical logical hashes are
distinct evidence. Fresh fixed publisher proof qualifies future output
only; it does not retroactively replace original source/proof/GO.
New report records original RUN statuses and strict FAIL unchanged,
separate readonly canonical-content verdict, and financial reruns0.
No new production callbacks, CSV accounting, START or RUN_SUCCESS.

## Stage2 qualification proposed, not executed

Preserve named sparse RED; root opens author-only fix window after
confirming C110135 unaffected. After fix run targeted new tests. Adapter
tests must reject wrong/fractional/nonfinite/missing/bool/unsafe values,
each authority mismatch, duplicate/foreign IDs, changed other field,
changed source/proof or mixed import context. Original strict FAIL must
remain FAIL; canonical view may pass only one exact allowed conversion.
Fit/ETL/execute/external readers patched to raise in saved-only tests.
Then root personally runs one full current fake producer with new cases,
double source/facts/environment bindings and both readers/comparators.
Integration blocker before that single wave: existing old producer runs
only test_c109_research.py and does not bind this new test file. Stage1
does not modify that old test/producer. Root must separately approve
append-only test collection/import under the task's later regression
scope, or a new qualified producer with both explicit test paths/seeds.
Otherwise the old63-test wave cannot claim to include these14 cases.
Actual original postcheck remains a separately authorized saved-only
command; old actual artifacts are never rewritten and no R is repeated.

Four design passes: complete RED/API mapping; expert source/authority
review; integration/performance/qualification review found missing live-
source after-fix compatibility and added pinned-context proposal; final
reread found no further stage1 omissions. Source injection architecture
remains explicitly awaiting fresh reviewer/root approval.

Later author report (not a checker rerun): fixed publisher targeted14PASS
1.03s, source SHAfe7240bdac1e86f5faaa4d295979a0b7a98d5342d0df00179e8c12600fb10581.
This does not qualify an adapter, alter original strict FAIL, or replace
root's later integrated full CHECK. No checker duplicate wave was run.
