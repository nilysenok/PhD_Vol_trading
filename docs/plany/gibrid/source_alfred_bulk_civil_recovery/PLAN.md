# Civil recovery V2, preparation only

Original STOP remains immutable: seven accepted carriers (VIX C01-C03,
VXV C01-C04), 896 keys, ten attempts / 648308 bytes. Failed VIX C04 POST:
URLError, status None, bytes 0, original cause UNKNOWN. No old receipt or
code is rewritten and the original run cannot be automatically re-entered.

Recovery copies accepted carrier/result/derived evidence byte-identically
with original receipt provenance, and publishes REUSED_MANIFEST binding the
exact complete original file set/SHA. Old files, including private cookie
files by hash only, are rechecked before network and after completion.

Exactly one authorized second attempt for VIX C04 and twenty first requests
remain. Persistent retry intent records attempt 2 and old failed receipt SHA;
RETRY_OUTCOME binds old receipt to new receipt/result or explicit STOP. No
second recovery or in-process retry occurs after any further failure.

Two anonymous contexts are restored privately if present/readable and fully
unexpired (valid empty jar allowed). Only unavailable/expired contexts cause
one fresh form GET per series; no new GET for safely restored contexts.
No auth, challenge bypass, JS, UA spoof, alternate endpoints or off-origin.

New worst-case budget: 2 forms + 21 POST + 21 same-origin 302 artifact GET =
44 requests / 12096108 body bytes including sentinels. Inherited ten attempts
and 648308 bytes are counted once: combined <=54 requests /12744416 bytes,
within original 58 /15794810 ceiling. Every partial/failure counts; orphans
retain reserved upper bounds and block automatic reentry. ZIP guards and
metadata-only README/header interpretation match the frozen original core.

Structured new URLError reason exposes only exception/reason types, numeric
errno/verification code or hash of textual reason. No raw error URL, cookie,
hostname, key or token is published. Original unknown reason stays unknown.

Independent review and committed ROOT_RECOVERY_GRANT.json are mandatory.
CLI: python3 -W error -m docs.plany.gibrid.source_alfred_bulk_civil_recovery.cli --self-test
Execution flag: --recover-civil-v2-root-authorized, only after root grant.
Source-model/predictor admission false; numeric API and audit are separate.
