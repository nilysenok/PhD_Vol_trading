# Actual six-key probes: metadata replay and semantic result

Literal independent replay PASS: twelve requests, 3626 observed bytes, all six
normal requests completed before the six extended requests. Exact official URLs,
status/content type/Content-Length, body SHA, vintage headers and raw dates/token
kinds/hashes agree with persisted outcomes. No Decimal, float, quote transforms,
HTTP, Russian targets or forecasts were used by this replay.

All six extended solo responses reproduce the bulk anomaly: observation
2018-10-08 is nonmissing under vintages 2018-10-05, 2018-10-06 and 2018-10-07 for
both series. Token SHA agrees exactly with the corresponding bulk cells. Ordinary
coed=D hides these rows by request construction; it does not repair or independently
validate the vintage. Endpoint-specific bulk behavior is therefore insufficient
to explain this case, and the proposed six standalone replacements are not cleared.

The documentary note in source_alfred_vintage_semantics/DOC_NOTE.md distinguishes
observation and vintage dates. Its official legacy workflow treats a last
observation later than its assigned release as an error requiring correction.
That historical workflow is not evidence of the current backend's precise cause.
No documented chronology convention for these Daily Close indices justifies the
observed cells. Provider cause remains UNKNOWN; no timezone shift, lag, calendar
repair or numeric missing reinterpretation is selected.

A diagnostic finite-prefix comparison may establish interface agreement for
observation dates <=D. It cannot certify historical availability or absence of
backdated revisions. Such a diagnostic must preserve the failed future-cell test,
use distinct archive-projection terminology and grant no replacement/source-model
admission. The original whole-bank gate remains FALSE. This does not prove that
all other archived vintages are false, nor does it provide their missing audit.

Reproduce: `python3 -W error -m docs.plany.gibrid.source_alfred_bulk_civil_probe_review.actual --check`.
