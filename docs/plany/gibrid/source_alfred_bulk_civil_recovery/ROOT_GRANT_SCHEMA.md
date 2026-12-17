# Root recovery grant

Root creates and commits ROOT_RECOVERY_GRANT.json after independent review.
Required fields: root_authorized=true;
scope=CIVIL3334_RECOVERY_V2_METADATA_ONLY;
cli_flag=--recover-civil-v2-root-authorized;
request_cap_new=44; body_byte_cap_new=12096108;
inherited_requests=10; inherited_bytes=648308;
reused=exact spec.REUSED list; retry=VIXCLS_C04;
first_requests=exact chronological remaining twenty batch IDs;
source_model_admission=false; predictor_admission=false.

provenance has code_sha256 (PRIMARY filenames), old_bindings_sha256,
independent_review_sha256 (validation.json), and original (the complete
original immutable guard provenance). RUN_INTENT also binds the new grant SHA.
Grant does not authorize another retry after a recovery failure.
