# Root grant: metadata-only preparation and exact DEV-only launch contract

17.12.2026. Actual DEV-only root grant committed **0285efa32** after code
commit d3a68a1c9. Code lock remains
cb0a4049353dba3bdf6a1ccd960f6da3bcbd4d02b622e3d073dfa1fe9a431750.
Root owns the active replay process; do not launch a duplicate. Static
SOURCE_REVIEW.json remains read_allowed=false, unchanged. Actual AUTH is
read_allowed=true and points to the separate ACTUAL_READ_AUTH_REVIEW.json.

## Small safe commit allowlist

Primary active files (no data/outputs, caches or draft locks):

```
docs/plany/gibrid/civil_provider_dev/PLAN.md
docs/plany/gibrid/civil_provider_dev/PASPORT.md
docs/plany/gibrid/civil_provider_dev/adapter.py
docs/plany/gibrid/civil_provider_dev/guard.py
docs/plany/gibrid/civil_provider_dev/run.py
docs/plany/gibrid/civil_provider_dev/seal.py
docs/plany/gibrid/civil_provider_dev/self_test.py
docs/plany/gibrid/civil_provider_dev/validate.py
docs/plany/gibrid/civil_provider_dev/SOURCE_CODE_LOCK.json
docs/plany/gibrid/civil_provider_dev/READ_AUTH.json
docs/plany/gibrid/civil_provider_dev/SOURCE_REVIEW.json
docs/plany/gibrid/civil_provider_dev/CHECKS.json
docs/plany/gibrid/civil_provider_dev/GRANT_STEPS.md
```

Independent review active files:

```
docs/plany/gibrid/civil_provider_dev_review/REVIEW.md
docs/plany/gibrid/civil_provider_dev_review/SOURCE_REVIEW.json
docs/plany/gibrid/civil_provider_dev_review/ACTUAL_READ_AUTH_REVIEW.json
docs/plany/gibrid/civil_provider_dev_review/guard_check.py
docs/plany/gibrid/civil_provider_dev_review/guard_validation.json
docs/plany/gibrid/civil_provider_dev_review/positive_check.py
docs/plany/gibrid/civil_provider_dev_review/positive_validation.json
docs/plany/gibrid/civil_provider_dev_review/validator_check.py
docs/plany/gibrid/civil_provider_dev_review/validator_validation.json
```

Primary SOURCE_REVIEW.json is a denial placeholder, not the independent
PASS. Actual auth points to civil_provider_dev_review/ACTUAL_READ_AUTH_REVIEW.json.
Neither denial placeholder nor old static verdict is overwritten.
Draft01/02/03 locks can remain untracked engineering history; not required
for execution. No old own_lj_dev/data, actual primary data/, engine/scaffold
changes, final panels or unrelated caches belong in this allowlist.

## Final two-phase workflow actually used

1. Root committed sealed code/static review with false auth. Metadata-only
   `seal.py --check` verified code/dependencies. Static review remains a
   code/pure verdict, not source-read authorization.
2. Root separately granted DEV-only engineering replay. READ_AUTH now has:

```json
{
  "scope": "CIVIL_OWN_LJ_DEV_PARITY_ONLY",
  "read_allowed": true,
  "endpoints": ["2016-12-31", "2018-12-31"],
  "availability_kind": "SIMULATED_REPLAY_CONTRACT",
  "metrics_allowed": false,
  "final_panels_allowed": false,
  "oracle_as_input_allowed": false,
  "independent_verdict": "docs/plany/gibrid/civil_provider_dev_review/ACTUAL_READ_AUTH_REVIEW.json"
}
```

3. Independent reviewer wrote a NEW ACTUAL_READ_AUTH_REVIEW.json, preserving
   old SOURCE_REVIEW.json/read_allowed=false. New verdict binds unchanged
   code-lock SHA cb0a4049... and exact AUTH SHA
   189eb49dd1916ecbbcdad94abe1a4ba6403a16a5702788e48c777f7a445d7c30;
   source_code_review_passed/read_allowed=true, same two DEV endpoints and
   simulated replay kind. It explicitly denies final/model/ingestion
   admission and new quality metrics; its scope is root-authorized DEV
   engineering parity only. Signature is not actual parity evidence.
4. Root committed AUTH + NEW verdict in0285efa32. Guard checks both current
   bytes against HEAD before model/source imports. A later changed grant
   needs a separately bound authorization verdict; never mutate the old
   static denial into a historical read grant.

The metadata-only guard passed. No final read or source-model qualification
follows from this engineering grant. Primary run currently belongs to root.

## Commands after committed DEV grant only

First metadata-only preflight (no scientific/source imports/panel decoding):

```
python3 docs/plany/gibrid/civil_provider_dev/run.py --preflight
```

Commands recorded for the authorized root run (do not duplicate it):

```
python3 -W error docs/plany/gibrid/civil_provider_dev/run.py --run
python3 -W error docs/plany/gibrid/civil_provider_dev/run.py --validate
```

--run builds its own54 outputs and append-only civil issue logs. --validate
uses old own_lj_dev ONLY as oracle:216 forecast matrices/308040 scalars,
separate abs AND relative bounds, states/features/teacher keys/cuts/weights.
No quality metrics or scoring extra civil issues. Readonly --check is an
optional complete replay for a justified reproducibility check, not another
candidate/model/parameter search. Any failed/partial outputs are preserved;
--run refuses overwrite. No silent retries or new target/clock conventions.
