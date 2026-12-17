# Root grant schema (no grant issued by this file)

After frozen independent review and both finite certificates, root creates
ROOT_COLLECTION_GRANT.json, commits it, then explicitly invokes:

python3 -W error -m docs.plany.gibrid.source_alfred_bulk_civil.cli --collect-civil-root-authorized

Required JSON fields:

* root_authorized: true
* scope: CIVIL3334_SOURCE_METADATA_ONLY
* cli_flag: --collect-civil-root-authorized
* origins: 1667; keys: 3334; carriers: 28
* request_cap: 58; body_byte_cap: 15794810
* source_model_admission: false; predictor_admission: false
* provenance object: code_sha256 (each PRIMARY filename to SHA),
  finite_registry_sha256, independent_review_sha256 (validation.json),
  civil_manifest_sha256. Every value must match the committed bytes.

ROOT_COLLECTION_GRANT.json must not exist as an automatic synthetic output.
No flag alone bypasses the committed grant, registry or independent review.
RUN_INTENT binds the checked provenance and grant SHA before first HTTP.
All actual responses remain opaque except bounded README/header metadata.
