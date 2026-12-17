# Combined civil bank: actual transport and metadata

Independent PASS, metadata only. All 28 bounded ZIPs were hashed and inspected
without decoding CSV observation rows. Literal README units/frequency/All
Observations and exact vintage headers/member hashes match stored metadata. All
3334 derived records join to their actual carrier/member/column/window identities.
Seven original carriers, results and 896 derived records remain byte-identical;
21 new carriers have distinct recovery network provenance. No reused carrier is
assigned a new receipt time or fabricated NETWORK request.

Original ten attempts/648308 bytes plus recovery 21 attempts/53479 bytes reconcile
to 31 attempts/701787 bytes. Durable per-request intents, raw-body hashes and
finished reservations agree; no in-flight holds or temporary/orphan files remain.
The recovery reused anonymous contexts and issued no fresh form GETs. Append-only
attempt-2 lineage binds the original failed receipt to the accepted new C04 receipt
and result. The entire original file set is unchanged, and the original URLError
cause remains UNKNOWN.

This review did not validate observation row windows, future-cell masks, finite
values, source alignment or numerical prediction quality. Those require the
separate source-audit grant. No HTTP, Russian target/forecast values or numeric
source cells were read. Source-model and predictor admission remain false.

Reproduce: `python3 -W error -m docs.plany.gibrid.source_alfred_bulk_civil_review.actual --check`.
