# Canonical Cboe dated-close metadata pilot: code preparation

Scope is the separately accepted CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1,
not an ALFRED repair, first-print archive or source/model admission.
The fixed pair/lag2/feature discussion predates the recorded accidental auxiliary
2026 search snippets. No endpoint, lag or feature is selected by model performance.

## Exact dataset requests and limits

Only these two official static artifacts, each once:

- https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv
- https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv

They were extracted from the official historical-data and VIX3M index HTML pages
without opening CSVs. The latter explicitly dates VXV→VIX3M to18September2017.
DISCOVERY.json records documentary provenance and current canonical qualifications.
No alternate host/file, current quote table, undocumented data endpoint, paid/auth
service, API key, cookie context, JS or browser challenge is used.

At most2workers/2GET attempts, noredirect/retry. Each bounded read requests at most
1,000,001 bytes (1,000,000 cap plus sentinel). Total observed body cap2,000,002;
partials/failures count and are retained. Timeout30s is the socket-operation timeout,
not a claimed wall deadline. An unexpected oversized transport partial is recorded
and rejects the run; no next network phase exists. Response resources close.
HTTPTransport consumes each fixed series once, including failed attempts.

## Metadata and protected numerical fields

Validate exact requested/final URL, status200, CSV-compatible MIME, identity content
encoding and matching Content-Length before parsing. Header candidate is exactly
DATE,OPEN,HIGH,LOW,CLOSE; date candidate is MM/DD/YYYY. Neither has been read from
a live CSV yet. Any incompatible response STOPs; no runtime schema relaxation.

All OHLC bytes remain opaque, including DEV prices. No Decimal/float, conversion,
finite/positivity tests, log/ratio or price comparison occurs. Parse only the date
column and structural delimiters. Retain date order/uniqueness through the prefix
and public date metadata only for2014-01-01..2018-12-31. Require nonempty coverage
in each DEV year, without inventing trading dates or interpreting absent rows.
At the first date after2018, stop date/row parsing and hold the entire remaining
artifact tail opaque. No later OHLC field is decoded, emitted or inspected.
This does not certify full-artifact date coverage or numerical source quality.

Original complete bodies, future tails and private response headers stay under
work/local_raw/.gitignore, never in the public artifact allowlist. Public result
contains bodySHA, header, DEVdate list/count, opaque tail hash/bytes and qualifications.
Unexpected final URLs are private; public failures retain only hash/identity flag.
Current receipt UTC is retrieval provenance, never historical known_at.

## Root seal, execution and outputs

Independent /root/review preparation must precede datasetHTTP. validation.json in
source_cboe_dated_close_pilot_review requires passed/preparation_only true,
network_collection_authorized false and exact code_digest. A separate root grant
must bind code/review/discovery/scope-decision and ancestor commit with byte-exact
sealed input checks. The grant itself must be exactly the nonsymlink local
ROOT_NETWORK_GRANT.json and byte-equal HEAD; a temporary/uncommitted grant cannot
start HTTP. Its scope is CBOE_CANONICAL_DATED_CLOSE_METADATA_PILOT_ONLY,
network_collection_authorized true; source_numeric_parsing_authorized,
source_model_admission and predictor_admission false. Fixed URLs, prefix and caps
are required. runner authorizes before transport imports/calls or work creation.

RUN_INTENT and both per-request intents/results/bodies are exclusive writes;
workers are drained on failure. Nonempty work/orphan prevents any automatic rerun.
A failed run is retained for independent diagnosis, never overwritten.

Preparation CHECK (artificial only):
`python3 -W error -m docs.plany.gibrid.source_cboe_dated_close_pilot.synthetic`

Actual (root only after frozen grant):
`python3 -W error -m docs.plany.gibrid.source_cboe_dated_close_pilot.runner --network-grant docs/plany/gibrid/source_cboe_dated_close_pilot/ROOT_NETWORK_GRANT.json`

Metadata success does not establish historical first publication, immutable EOD,
complete method-chain equivalence, valid numerical units/values or predictive
quality. Live2013 evidence and dated2014 VIX change differ from prelaunch backfill.
Current canonical closes may revise; one fixed snapshot is the conditional object.
Any subsequent DEV numerical source audit/card requires a separately fixed scope.
ALFRED whole-bank and forensic equality failures remain unchanged.
