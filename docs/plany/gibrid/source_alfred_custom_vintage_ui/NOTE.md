# Custom vintage resolution: backend rule remains UNKNOWN

Only saved official HTML/React code and already-read official Help were
inspected. No HTTP, quote rows, data probes or Javascript execution.
Exact input SHA and permitted field/date metadata are in UI_METADATA.json.

Saved bulk forms expose a plain text entered_vintage_dates input with no
inline event handler. Their listbox helper selects/deselects revision
options; it does not resolve entered dates. A server may still interpret
the POST field: no server source implementation is present in these files.
Absence of visible code is not proof that normalization never occurs.

The entered text field also advertises maxlength=500. A space-separated
list of 128 ISO dates is 1407 characters, exceeding that browser typing
limit. Accepted artifacts had 128 requested headers, so header truncation
is not established; neither does acceptance prove that this long direct
POST exactly matches an interactive typing workflow. This is a separate
UI-contract fact, not an explanation of the observed date-support defect.

The saved graph React handler validates the typed date format, dispatches
the original text in setVintageDate, and reducer/setFredSeries assigns it
without nearest/ceiling/floor resolution in that traced path. This graph
UI path is NOT the bulk form's server implementation. It cannot certify
the bulk export's actual-vintage lookup, even when the displayed header
equals requested D. No identified first-party code documents a next or
nearest mapping for the server under investigation.

Both saved form revision lists contain 2018-10-05 and then 2018-10-09,
not 2018-10-08. Thus a hypothesis limited to rounding ONLY non-listed custom
dates forward does not by itself explain reported future cells under D05:
D05 already is a listed revision date. A strictly-greater boundary bug,
internal interval expansion or incorrectly assigned archived content is
still possible, but none is established by this metadata observation.

Official Help permits arbitrary entered dates for a historical as-of view.
Its statement that revision dates closely correspond to release dates is
a description of those lists, not an instruction to choose the nearest
release or a documented algorithm for custom-date rounding.
[Download Data Help](https://alfred.stlouisfed.org/help/downloaddata)

The reported 157/990 mismatch pattern and zero common-token differences
may motivate a separately bounded test of resolution; they are not proof
of a mapping rule. This inspection adds no numeric observation or new data
request and makes no assumption that normal-window clipping restores PIT.
ALFRED FAIL, requested-D/actual-state uncertainty and source gates remain.

CHECK: python3 -W error -m docs.plany.gibrid.source_alfred_custom_vintage_ui.inspect_saved --check
