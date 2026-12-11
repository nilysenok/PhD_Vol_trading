# C108 author implementation — prereg d67979d8f / task13da60ab4

Scope: новые c108_*.py кроме independent*, этот state/verdict.
Автор тесты/чужой код не меняет; C107 source/tests frozen.
Никаких history/fit/actualN/R/V108 до отдельного root GO.
Только fake, включая generic2022. Не oldC108s/96/razbor.
CLAUDE/polnota/профильные правила прочитаны; KANON_EXPRESS
отсутствует в worktree, прочитан read-only из основной копии.
Ничего туда не писалось. Scientific contract — только FINAL C108.

## Разделение модулей/API до первой реализации

spec: NAMES,delta/edges/registered centre/neighbours; no import I/O.
models: round_even_ratio(n,d),target_ticks(y,delta=1e-8),
bin_features(X,kind='BASE'),fit_integer(Xbins,target_ticks,
stages32/min_leaf100),predict_integer(model,Xbins); widths8/10/12.
context/features: prepare_market(frames,calendar=None),
snapshot(context,T)->17pointwise records, current/lag primitive
as-of closedT; normalize/standard_days shared canonical boundary.
teacher: unit_values(raw,GLOBALK,rates,entry,exit,campaign_id=None)
->days/ledger/N/D/RF/y_exc/ticks/end; paired_values(... original
entry,keep_exit,exit_exit,parent=None)->paired target/full context.
paper: paper_samples(market,name,context=None)->samples,paper_days,
paper_ledger,context; continuation_samples(...)->nodes/node_exit_days.
Samples preserve original signal/entry/frozen A*/lower/target/cap.
training: fit_year(samples,name,year,head), annual(...,years=None),
heads M1 scaled (exc forablation),M2 nominal+duration,
M3 fresh+continuation. SameM2 selected IDs/order enforced.
execution: execute(frames,opportunities,models_byyear,name,
feature_context,parameter=None,ablation=False)->positions/ledgers/
campaigns/states/decisions/predictions, snapshot-entryyear.
pipeline: central_result(market,name,parameter=None,ablation=False,
years=None),control_result(full,standard,original,op)->C107container
{views:{primary/fixed4:{market,tables,metadata}}}.
stage/reproduce/saved: exact8callbacks/14moneyviews,durable lifecycle,
run(rootGO+syntheticproof)/verify/compare saved-only.
Provenance includes before/after source/input/contract/environment
actual CHECK, not declarative PASS. No history command invoked now.

Shared: canonical c103 normalize/standard_days, selected ETL/rate/unit
and unchanged I/P/ST/legacyE/control primitives/artifact fsync.
Own: C108 ticks/fit, feature assembly, teacher/pool/windows/paired
cash accounting, action/execution/state and saved semantic validators.
Никаких shared authorfit/labels/poz с независимым checker.
API status: agreed with c100_102_audit before implementation.
New author core modules spec/models/context/features/teacher/paper/
continuation/training/execution/pipeline are importable. New saved,
saved_models/saved_teacher/persistence/stage/registry/provenance/
reproduce/compare/proof added; not yet final independent CHECK.
The feature snapshot NameError was independently reproduced and
fixed to explicit pointwise False; targeted pointwise1PASS0.74s.
No C107 file changed; py_compile new core PASS. All functions<=60,
all modules<=500 in current AST inspection. History/fit/N/R/V108=0.
Current short CHECK57PASS6.84s. Checker rich fake S5 exact paper/
position/target comparison PASS; full fake BOTHrole14views pending.

## Структурный допуск до108R

Root сообщил C1072015 RECOVERY support919/933 и ACCEPT970/966.
C108 M1 uses RECOVERY; M2 uses ACCEPT; M3 FRESH also uses ACCEPT.
Target/features/CONT differences do not increase fresh closedpool.
All six freshheads2015 below1000 => no entries, no inherited2014
positions => flat2015/Sharpe0 => all-years>0 primary fails.
Это conditional proof по root savedfacts; не actual108count/PnL.
Checker independently confirmed pool equivalence from card/source
and root-provided counts; structural proof SHA recorded in author
verdict. Full fakeproof remains pending. Пороги/card/
source не меняются;108history/R/V остаются запрещены.

## Уточнённый root scope после structural NO-GO

Разрешена только доводка experimental fake all6/BOTHroles14views,
saved verify/compare/proof. Actual108R запрещён окончательно.
run/proof_guard/historical_body unconditional DENIED доOUT/proofread/
ETL, никакая syntheticPASS/ROOT_GO строка не даёт разрешения R.
Proof scope=experimental_synthetic_only;
structural_admissibility=NO_GO; real_history_permission=False.
Mutual source freeze20модулей:
efc22c6f5714b0d30b40d7305f0a9ab9c8cd6424759e8d6dc2ba84322b1ec3e9
(SHA canonical map relativepath→filesha). Checker1serialheavywave,
автор параллельный rich pipeline не запускает. Никаких109source.

## G1 Exact numerical learning/actions
CHECK: python3 -m pytest tests/diap/test_c108_research.py -q
EXPECT: own integer32/depth2/minleaf100 matches independent scalar;
F10/F8/F12 bins, target units and M1ratio/M2predicate exact.
EVIDENCE: CLOSED. Final93PASS; independent scalar/author integer
models and dimensional actions match. proof02/root CHECK below.

## Промежуточный полный CHECK (не финальное закрытие)

CheckerFULL81PASS494.44s: all6 genuine fakefits/nonzeroactions,
author14+own14views,core/metricsΔ0. Firstproof immutable.
Postreview own trace largeinteger publisherprecision и author saved
candidate unitrange исправляются/проверяются отдельными negatives.
Мой concrete .5 publisherrepro затем fixedguard finite{0,1}/2014flat;
teacher/fit/action/book при этом unchanged. Финальный source/check
будет новым; до него GATES целиком не объявлены closed.

## G2 Causal features/teacher labels
CHECK: same independent synthetic/mutations.
EXPECT: prefix/peer availability, N/D LTR, no doublefee/RF,
whole KEEP/EXIT commonentry/exposure; strict closed+1day purge.
EVIDENCE: CLOSED. Final93PASS: whole/compact paired targets,
raw/day/RF bindings and mutations; all6 teachers exact0delta.

## G3 Annual heads/generic snapshots
CHECK: fake2022/annualpurge/entry-year mutation cases.
EXPECT: caller years/None calendar>=2015; support1000 each;
sameM2 IDs/order; no-fit no fallback; active old snapshot persists.
EVIDENCE: CLOSED. Final93PASS: strict purge, same M2 IDs/order,
generic Jan2022 entry-snapshot/nofit and future labels/rates cases.

## G4 Execution/actual book
CHECK: known fills/div/v0/gaps/barriers/caps/CONT synthetic.
EXPECT: actual nextbar, hardrules priority, no2014inherit,
unit long/fee/TRUErates; labels independent actual learned exits.
EVIDENCE: CLOSED. Final93PASS: nextbar/gaps/hardrules/2014flat,
all6 nonzero fake actions and independently computed books exact.

## G5 Complete positive fake pipeline
CHECK: genuine1000+pastlabels→32stage→nonzeroactions→book BOTHroles.
EXPECT: all6centres,2controls,14views,6+9 metrics/years/R1/R2/W5/
primary from OWN books; no mocked fit, no empty-only proof.
EVIDENCE: CLOSED. Genuine fake support>=1000, full32-stage fits,
all6 centres, author14+own14 views; all15 metrics/years/R1/R2/W5/
primary and core models/actions/teachers exact0delta.

## G6 Persistence/source/proof/failure
CHECK: run/verify/compare CLI, saved mutation and loader/fit poison.
EXPECT: complete teachers/models/actions/financialtables/metrics,
immutable failures/START, actual before-after hashes and saved CHECK;
no strategy/ETL/fit replay forverify/compare.
EVIDENCE: CLOSED. Final93PASS: saved verify/compare, lossless
largeinteger traces, publisher corruption/finite unit positions,
durable failure and immutable outputs. Actual history CLI DENIED.

## G7 Feasibility/frozen boundaries
CHECK: toy timing/memory; AST500/60; C107/ref source byte checks.
EXPECT: no per-node wholemarket run, boundedday EXIT accounting,
no parameter reduction/oldsource changes; history0.
EVIDENCE: CLOSED. AST500/60PASS; peak1331822592bytes in final
single serial fake wave. Root verified38 frozen107 sources plus
112-source/9-contract/environment5 bindings. History0.

## G8 Four author passes + root CHECK
CHECK: implementation/expert review/defect pass/repeat + parent tests.
EXPECT: no uncovered requirement/no TODO; report closed N/8;
history remains forbidden until separate root GO.
EVIDENCE: CLOSED. Implementation, expert review, reproduced
defect fixes and repeat completed. Checker93PASS498.96s; parent
personally93PASS498.52s exit0. No new checks run for this closure.

## FINAL — experimental code PASS, author8/8

Root CHECK: python3 -m pytest tests/diap/test_c108_research.py -q
Result93passed498.52s exit0;
log /tmp/diap_c108_parent_experimental_check.log.
Independent proof02 SHA256:
2350de51ff2034c6bb78be62d9581a3fa6a9c3f076f0136ecbd482f6adae2487.
Before==after; root personally verified112sources/9contracts,
38frozen107/environment5 against proof02. Source/test/proof frozen.
Final scope=experimental_synthetic_only; actual history0;
structural_admissibility=NO_GO; real_history_permission=False.
Structural proof2b0a remains unchanged. This is NOT RGO and NOT
a measured C108 financial result. run/proof_guard/historical_body
remain unconditional DENIED. Source commit is performed by root.
Only this state and author verdict changed for final closure.
