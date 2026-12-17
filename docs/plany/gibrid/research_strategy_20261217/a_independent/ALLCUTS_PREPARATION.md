# Independent all13 TRAIN preparation

Pure/fake checks passed. No source or model numerical input was read in preparation.

The runner reads the raw past once (date/ticker/rv only, 2014-06-09 through 2017-12-31) and makes its own strict cut prefixes. It reuses the already successful independent polished first result and its strict first-origin forecast proof. The remaining twelve prefixes use the existing independent decoder, filter, adjoint, BFGS and centered refinement: old D and FULL first complete at 1e-7, FULL starts from old D, then both endpoints are polished to 1e-9 with the remaining total 2000 iterations per branch. No primary theta is an optimizer input.

At most three independent spawned workers run together. Each prefix has an exclusive directory and immutable emitted branch points. A failed or timed-out batch prevents dispatch of the next batch; all attempts remain. Per-cut wall cap is an explicit root argument. The first-cut measured 91 seconds is not a bound for later prefixes.

The old completed primary receipt supplies the exact 13-cut/18-scope schedule and past digests. It does not need the new primary POLISH1 results. Training completion writes `passed:false` and no forecast receipt; old prefix identifiers are explicitly old authority identifiers. Later comparison must bind the new primary receipt and all54 forecasts by cut, past digest, and delivery mapping. This preparation grants no source read, full training proof, forecast equality, quality admission, or final-data access.

Command template (root supplies immutable artifact SHA and explicit wall cap):

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.train_allcuts --root-authorized --workers 3 --per-cut-seconds WALL_CAP --out NEW_OUT --primary-receipt OLD_FIT_RECEIPT --primary-receipt-sha256 OLD_RECEIPT_SHA --first-result OWN_POLISHED_FIRST_RESULT --first-result-sha256 OWN_FIRST_SHA --first-parity FIRSTCUT_POLISH1_COMPARISON --first-parity-sha256 FIRST_PARITY_SHA
```
