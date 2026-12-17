# Accidental broad counter-search output

Recorded17.12.2026 during the continuing G006 DEV work. This note corrects
unqualified statements that all sealed material was entirely untouched.

A root search for the attempt counter used:

```
rg -n '226166|225302' docs/plany/gibrid --glob '*.md' --glob '*.json' --max-count 2 | head -35
```

The numeric substring also matched serialized numbers inside old certificate
JSON. The tool returned heavily truncated output, including a fragment from
`docs/plany/gibrid/g006/reserve/r10b/out/certificate.json`, rather than only
counter records. The root saw certificate-format numerical tokens and metadata
in that fragment. This was an accidental disclosure, not a metadata-only
search result, and must not be described as pristine non-access to sealed files.
The exact underlying evaluation domain is not established by the truncated
snippet; no further opening was performed to determine it.

No certificate was rerun, reconstructed, optimized or used as model input.
Do not use the fragment to choose a model, coefficient, sign, threshold,
source, hypothesis admission or claim about goal attainability. Do not reopen
the certificate or repeat its numerical content here. Root counter searches
are now confined to known counter/receipt/ledger files, not numeric-substring
searches across the project. Filename-only discovery is a separate operation.

The intentional new841 computations used only the registered2016/2018 DEV
endpoints, immutable source/feature inputs and scoped staged authorizations.
Their quantitative results and independent reproductions are retained. The
accidental exposure remains a separate limitation for protocol-level acceptance;
this note does not erase it or grant permission for new final/test2019/OOS/
R22/DM numerical views. Current main H152_P22 is unchanged and goals remain open.
