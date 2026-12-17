# Independent CBOE DEV pair API preparation review

PASS for preparation only, candidate code digest
`7c0c1cea52895ebbb5f00af03fa4b732951ec28c7aa03bbbb2641e8df6c8c2ce`.
The default model-source authorization remains false. No actual API source
load, CLOSE read, network request, model run or final data read occurred.

The API selects each series' latest row at or before origin minus two
calendar days, then checks the inclusive [cutoff minus 21 days, cutoff]
window. It preserves missing, invalid, zero and negative latest-row status;
it does not search for an older positive row or an older common date.
Pair values require two positive finite Decimal values with the same latest
observation date. Ages at origin and cutoff remain separate. Early windows
are explicitly partial within the registered 2014 prefix. Origins outside
2014–2018 stop before permission or source access.

The new permission is separate from completed CLOSE validation. The guard
requires exact authorization scope/prefix and false fit/final/transform/
parameter flags, the new committed grant, current code and upstream parser
hashes, validated snapshot identities, and the independent numeric signature.
Both loaded bodies are hashed before importing the CLOSE parser. Provider
rows, version identifiers and typed values are immutable. Reuse verifies
current permission/code/signature bindings. Static inspection confirmed
these loader paths; actual validated bodies were not opened in this review.

Independent fake-git tests cover every sealed metadata/code path, ancestor
and prior-grant rejection, grant capability mutations, six contradictory
source authorization mutations, and default denial before body reads.
Invented Decimal rows cover exact window boundaries, stale rows, invalid
latest rows, zero/negative distinction, unequal latest dates, partial early
coverage, version identity and future-row prefix invariance. Tests run with
network creation forbidden. The primary synthetic suite also passed.

This is conditional canonical dated EOD history that may revise. It is not
a first-print, as-published or actual machine-delivery certificate. The
ALFRED failures remain unchanged. A future explicit source/card grant is
required before actual API use; this review grants no model fitting,
log-ratio computation, predictor qualification or final admission.

Check: `python3 -W error -m docs.plany.gibrid.source_cboe_dated_close_api_review.check --check`.
