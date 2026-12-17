# Civil bulk collector: runnable preparation, network closed

This separate implementation supersedes native-grid collection for source
coverage only. It never changes old 18-batch code, pilots, strict results,
recovery V2, teachers or scored dates. Frozen civil plan defines 1667 daily
origins, 3334 keys, 28 carriers (26 x 128 and 2 x 3), D = origin - 2 days.

Two anonymous series workers each GET one form, then POST 14 exact batches.
Each POST permits at most one same-origin 302 artifact GET. No retry or
automatic orphan re-entry. Global persistent reservation: 58 requests and
15,794,810 body bytes including failed/partial/sentinel reads. ZIP limits:
512,000 compressed, 5,000,000 uncompressed per carrier; no extraction.
Intents/results/partials and true carrier/member/column hashes are retained.
Derived records are DERIVED_BULK_SNAPSHOT, never fake NETWORK solo CSVs.

Network gate requires committed code, civil date plan, independent static
review and explicit finite-info certificates for BOTH series. Original VIX
strict parity FALSE is preserved and bound. It is not replaced by a PASS.
The new LAST_FINITE21_V1 API is an approved lossy projection with its own
certificate; negative/zero finite values are valid source observations.
Positivity for logarithms belongs to a later model gate.

Readonly state() parses only the selected column's finite cells in its own
[D-21,D] window. Future selected cells are checked before Decimal. Caller
sees only finite value/known/date and ages: origin-observation versus
D-observation. No row count, later column, latest-row NA, carrier date or
union-grid mask enters this view. audit_provenance() is explicitly separate.
An absent exact vintage raises NO_COLLECTION, never provider missing or
carry-forward. A complete window with no finite cell is NO_FINITE_IN_WINDOW.

Source-model/predictor admission remain false. Numeric API is separately
root-authorized; collector is metadata-only. Full independent source audit
is required after real collection. No model fits, labels or final data.

CHECK: python3 -W error -m docs.plany.gibrid.source_alfred_bulk_civil.cli --self-test
STATUS (HTTP0): python3 -m docs.plany.gibrid.source_alfred_bulk_civil.cli --status
NETWORK: --collect-civil-root-authorized only after frozen review/root grant.
Registry nulls intentionally block network until both signed inputs exist.
