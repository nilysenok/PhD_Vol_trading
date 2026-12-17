# PURE boundary STOP before seal

Original ENGINE_MANIFEST engine_provider SHA8095cdba7de4f1f8b37d1c63c2a7702051b234baa640b7c2e26b40e908eb9e96;
engine_teachers SHA228b1e8852e49641856ec0b229df352bb76509fe36e6074424ce1508f77b8dbf.

1. open_day(arrivals=(row for row in [valid_receipt])) returned51 requests,
   snapshot_receipts length0. all() consumed the iterable before sorted().
   Independent engine_check.py original traceback preserved in sibling .log.
2. A positive finite denominator1e-320 and positive finite target produced
   Teacher.ratio_hex='inf' rather than typed absorbing STOP. This was first
   isolated in an artificial fixture; the independent regression now supplies
   tiny denominator through public IssueLedger.record only, without private
   storage edits. No real data/source/model reader was involved.

Requested fix: materialize arrival iterable exactly once (or reject its schema),
finite-positive ratio guard before teacher append, and corresponding fixtures.
No math/objective/horizon thresholds are changed by either fix.
