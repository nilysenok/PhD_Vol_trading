# A1 QUALITY caller: registered20 rules, preparation before losses

No model/HP changes. Separate QUALITY_READ_AUTH=false; process77 and HEAD7
locks/grants remain unchanged. No currentY/ref array/loss reads by this prep.

1. Exact order: B,XP,T0,C_J,L_J,D,R,F835,V837,N838,A838,K838,V838,I839,
   K839,S839,C840,H840,S840,K840. B accounting only. S840 competes with
   all15 old controls plus C840/H840/K840,18 competitors,54 keys,1080 ledger.
   No invalid830 input, closed retrain, final/test2019/OOS/significance route.

2. Frozen screen591.metrics/evaluate define literal M17: y>0, target zeros
   counted but excluded from loss, NaN right-censor preserved, per-name n_i,
   average name QLIKE, average name RMSE and MAE. No row/mask replacement.
   Annual ticker/month/t groups retain legacy 1/(17*n_i) contributions.
   Candidate must beat ALL competitors by1e-12 in each block. Breadth is the
   SAME9 names beating ALL on legacy weighted ticker dq with the same strict
   1e-12. RMSE/MAE<=XP and L_J. Warm3/4 full or9/12 T2019 plus outer and
   breadth>=9, all6. No source/cold/fallback row exclusion at scoring.

3. Reference metadata step after code commit, no array decoding:
   python3 -W error -m models_v2.gl3v.gibrid.a1_quality_refs840 --seal-metadata
   It verifies frozen old proofs and opaque whole54x5 reference SHA, creates
   QUALITY_REFERENCE_IDENTITY.json exclusively. This is bytes-only DEV
   metadata, not permission to read forecasts/targets or a quality evaluation.
   Root commits the identity and independent static QUALITY review.

4. QUALITY grant is separate. It requires read_allowed/current_Y_allowed/
   quality_allowed=true, all significance/final/test2019/OOS/retrain=false.
   New actual review binds final QUALITY auth SHA, QUALITY caller lock,
   independent HEAD report SHA, HEAD manifest SHA, reference identity SHA.
   Original static false review is preserved. Base preflight verifies the
   unchanged HEAD/process locks, source/key proofs and scoped native artifacts.
   Independent HEAD must pass true Decimal certs/rawY_h/LJ_h/join/cap/all6.
   Entire HEAD54 and reference identities checked before any decoder.

5. Root-only CLI:
   python3 -W error -m models_v2.gl3v.gibrid.a1_evaluate840 --preflight
   python3 -W error -m models_v2.gl3v.gibrid.a1_evaluate840 --release
   --check is readonly identical replay. Quality output deep_840_A1/data starts empty; pure deep code and sibling
   diagnostics are separate. Exclusive
   RUN_INTENT precedes readers; EXPOSURE.jsonl records decoded20-rule inputs
   before metrics so a partial failure cannot disappear. Do not retry/delete.

6. Loaders check exact branch/h/names/s/nativeLJ across legacy and allrefs;
   own nativeY==legacyY and positive cells satisfy s<v_h<=original block.end.
   No recomputed targets, no new IRAO current-label selection. Old ready19/
   IRAO and joint maturity already apply to HEAD training; current score uses
   literal legacy labels. Source raw frame only supplies legacy t diagnostic.

7. Counter before actual quality226166. Precontrol/kernel/head predictions
   are separate and do not increment ledger. Successful actual release adds
   exactly1080→227246; root updates registry only from QUALITY_RECEIPT.
   If partial, preserve intent/exposure and report exposed blocks separately.
   Readonly verification is the same release, not a new candidate counter.

8. Outputs ledger.csv/groups.csv/days.csv/decision.csv plus intent/exposure/
   QUALITY_RECEIPT. No p-values or final metrics. Independent scorer must
   verify all1080 rows/SHAs/18 competitors/6 decisions before scientific
   report. Fixed DEEP_PLAN follows; no sign/step/priors chosen from outcomes.

Pure CHECK: python3 -W error -m docs.plany.gibrid.prospective_840_A1.quality_synthetic
Pure gate: python3 -W error -m docs.plany.gibrid.prospective_840_A1.quality_guard_synthetic
