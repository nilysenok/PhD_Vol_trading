# Pure prototype review corrections

The initial fake prototype exposed mutable ledger dictionaries, reversibly read-only
NumPy contexts, and a raw-row-mass no-peer prior. These were implementation gaps,
not findings from source values or performance. The corrected prototype stores tuple
contexts and float anchor snapshots, exposes mapping views without mutation methods,
and rejects a second `(task, origin, branch)` issuance even under another ID.

The caller declares one context dimension; vectors and policy coordinates are checked
against it before issuance. HELD09 means availability at or before origin I09, not merely
before LATE. Missing H152 still produces UNAVAILABLE rather than a replacement anchor.

No-peer shrink and local prior variance now use effective whole-block weight, with each
block represented by its maximum kernel weight. Repeating identical observations of one
physical target does not create independent support. This remains a working cluster
proxy, not a confidence guarantee; different legitimate past issuance contexts may
change the conditional mean. Peer-task copies on the same dates retain the existing
invariance check.

Both commands pass with warnings treated as errors:

- `python3 -W error -m models_v2.gl3v.gibrid.per_task_hybrid.synthetic`
- `python3 -W error -m models_v2.gl3v.gibrid.per_task_hybrid.review_synthetic`

The second checks snapshot isolation, read-only views, semantic duplicates, invalid
context dimensions/indices, late quotes falsely tagged HELD09, and same-target support
invariance. Inputs are manufactured. No source/closed reads, model fits, numerical
DYN842 changes, quality evaluations, or new hyperparameters were introduced.
