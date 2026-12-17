# Actual Cboe metadata pilot: literal replay

PASS under the metadata-only scope. Two official artifacts total697244 bytes.
Both have1258 DEV date rows from2014-01-02 through2018-12-31. Exact URLs,
status/MIME/Content-Length, body SHA, header/date format, ordering, public date
metadata and protected-tail SHA match the saved primary results. Both per-request
intents and completed-run counts agree; no retry or extra dataset request occurred.

The literal replay imports no primary metadata parser. It reads only header and
date bytes through the first post2018 boundary; all OHLC fields remain opaque,
including DEV prices. The remaining tail is neither iterated nor decoded. No
CLOSE/other-price conversion, new HTTP, model, target or forecast read occurred.

This confirms the candidate DATE,OPEN,HIGH,LOW,CLOSE and MM/DD/YYYY schema for
these frozen snapshots. It does not validate numerical positivity, value units,
paired closes, historical first prints or absence of retrospective corrections.
The canonical dated-close qualification and all ALFRED failures remain unchanged;
source-model and predictor admission are false.

Reproduce: `python3 -W error -m docs.plany.gibrid.source_cboe_dated_close_metadata_audit.check --check`.
