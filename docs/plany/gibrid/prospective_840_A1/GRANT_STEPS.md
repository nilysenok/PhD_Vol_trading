# Root-only A1 PROCESS grant after static seal and signed keys

Instructions only. Current READ_AUTH and HEAD_READ_AUTH remain false;
this document grants no source/model access. Preserve independent static
verdict (read_allowed=false); create a separate actual process authorization
review, as in the earlier civil DEV workflow. Do not edit the static verdict.

1. Commit caller/spec/pure/73-file SOURCE_CODE_LOCK and the independent static
   review. Independently admitted KEYS_VERDICT must already be committed;
   its BYTE_IDENTITY/source resolver chain of 4 files must remain frozen. Native civil
   manifest is committed separately; its NPZ/JSONL remain hash-bound artifacts.

2. Root updates READ_AUTH only, keeping HEAD_READ_AUTH=false. Required values:
   scope=A1_OWN_RAW_DEV_ONLY; read_allowed=true; head_fit_allowed=false;
   quality_allowed/final_allowed/closed_retrain_allowed=false;
   endpoints=2016-12-31,2018-12-31; clock=DATED_AS_STORED_CONDITIONAL_REPLAY;
   keys_verdict=docs/plany/gibrid/source_s01_canonical_keys/KEYS_VERDICT.json;
   source_code_lock_sha256 exact current 73-file lock digest;
   independent_static_review NEW actual authorization-review path.
   Despite the legacy field name, this pointer must reference the separate
   actual-review artifact; the original static false verdict stays intact.

3. The NEW review must bind these exact fields before root commit:
   scope=A1_OWN_RAW_DEV_ONLY; read_allowed=true;
   source_code_lock_sha256=SHA256(SOURCE_CODE_LOCK.json);
   auth_sha256=SHA256(the exact final READ_AUTH.json bytes);
   keys_verdict_sha256=SHA256(committed KEYS_VERDICT.json);
   native_manifest_sha256=SHA256(civil_provider_dev/data/manifest.json);
   keys_independent_review_sha256=SHA256 of the committed
   source_s01_canonical_keys_review/actual_validation.json.
   READ_AUTH keys_independent_review points to that exact independent file.
   Include independent static-review path/hash/reason and process-only scope;
   no head/currentY/loss/final permission. The auth/review are not in code
   lock, avoiding a hash cycle; both must be committed and frozen by guard.

4. Root runs metadata-only first:
   python3 -W error -m models_v2.gl3v.gibrid.a1_screen840 --preflight
   Then one coordinated actual process/precontrol run:
   python3 -W error -m models_v2.gl3v.gibrid.a1_screen840 --run
   Root owns the PTY; no duplicate agent runs. Outputs early_840_A1_inputs
   must initially be empty. Preserve any interrupted/STOP attempt, no delete.

5. Readonly rebuild, if root authorizes the check under the same process grant:
   python3 -W error -m models_v2.gl3v.gibrid.a1_screen840 --check
   Independent reference verifies source versions/physical prefixes, all 54,
   P/R/presence/state/immutablewarmteachers/ranks/all 6 potential. A complete
   manifest reports failure too; all 6 false is not an exception/retry trigger.

HEAD fit remains a separate future grant and checker after process admission.
Neither grant opens final/full/test2019/OOS or qualifies the overall hybrid.
