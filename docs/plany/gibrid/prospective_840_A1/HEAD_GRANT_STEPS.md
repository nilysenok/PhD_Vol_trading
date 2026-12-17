# Root-only HEAD grant, after independent process PASS

Instructions only. Current HEAD_READ_AUTH=false; no actual HEAD fit allowed.
Keep process READ_AUTH, process77 lock and process RUN_INTENT unchanged.

1. Commit the 7 HEAD caller files, HEAD_CALLER_CODE_LOCK and the independent
   HEAD static review. Original static review stays unchanged. Commit the
   exact complete process manifest and independent process_validation.json;
   both must report potential6/6. Do not treat primary potential alone as
   independent admission.

2. Root updates ONLY HEAD_READ_AUTH, preserving all scoped endpoints and
   DATED_AS_STORED_CONDITIONAL_REPLAY. Set read_allowed=true and
   head_fit_allowed=true; quality/final/closed_retrain stayfalse.
   source_code_lock_sha256 remains BASE process77 digest d7d2fcb1...;
   head_caller_code_lock_sha256 is separate HEAD digest728b257d... .
   process_independent_review is review_840_A1/process_validation.json,
   process_independent_review_sha256 exact final report digest.
   independent_static_review points to a NEW actual HEAD authorization
   review; never overwrite the existing static false authorization record.

3. NEW actual review must contain scope=A1_OWN_RAW_DEV_ONLY,read_allowed=true
   and these exact digests: auth_sha256 of final HEAD_READ_AUTH bytes;
   source_code_lock_sha256 of base77; head_caller_code_lock_sha256;
   keys_verdict_sha256; keys_independent_review_sha256;
   native_manifest_sha256; process_independent_review_sha256.
   Include static-review file/hash/reason. Auth/review are not inside either
   code lock, so no hash cycle. Both are committed/frozen before preflight.

4. Root runs metadata-only first:
   python3 -W error -m models_v2.gl3v.gibrid.a1_fit840 --preflight
   Then one coordinated primary fit/issue/support run:
   python3 -W error -m models_v2.gl3v.gibrid.a1_fit840 --run
   Root owns the PTY; no duplicate agent runs. OUT early_840_A1 starts empty.
   Exclusive RUN_INTENT is saved before the first label read/fit. Preserve
   failures and partial files; no automatic deletion or restart.

5. Independent HEAD checker verifies minima/exact Decimal certificates,
   true selected Y_h/LJ_h/source-quarter/maturity, all54 native and civil
   issued formulas, C_ONLY/fallback, actual support6/6. It uses only this
   HEAD grant; no new current outer Y or loss access. Readonly rebuild, if
   root authorizes: python3 -W error -m models_v2.gl3v.gibrid.a1_fit840 --check

Even HEAD actualsupport6/6 is not quality or goal completion. Freeze a
separate scorer/release with all old strong controls before reading any
current losses. No final/full/test2019/OOS or closed retraining permission.
