# Immediate fixed deep execution842

The existing pure adapter is now wired through `execute.py`/`export.py`. No new authorization layer or numerical protocol is introduced. Existing `run842_evaluate.preflight('quality', True)` must succeed, and the same completed committed QUALITY_RECEIPT/EXPOSURE/table hashes must be present. The root postquality flag is the execution purpose; it cannot bypass the full independent TRAIN/forecast gates or current-Y permission.

After root completes and freezes the existing QUALITY842 outputs:

```sh
python3 -W error -m docs.plany.gibrid.deep_842.execute --root-postquality
```

Default output is `docs/plany/gibrid/deep_842/data`; an explicitly fresh `--out` can preserve another first attempt. Default invocation has no data reads. No actual execution has been performed in preparation.

Only the already authorized native civil-provider Y/v/L_J and issued DYN54 forecasts are loaded, after immutable hashes. Their exact float64 Y/LJ/forecast hashes must equal QUALITY EXPOSURE. No raw source, future labels, fit theta, old24 control arrays, optimizer, mechanism reader or counter increment is introduced. Native date/name/h/cut/end join and original target maturity are enforced. Each contrast's loss is reconciled to the released ledger before export.

Outputs: transport.csv162 fixed block/contrast rows; profiles.csv for the five original partitions; concentration.csv for fixed best1/best5 origin and actual-target removal; tasks.csv2754 per-name/block/h/contrast rows; tasks_outer.csv306 (51 per branch and contrast); target_episodes.json with separate h/origin contributions; ANALIZ.md; DEEP_RECEIPT.json. The counter remains equal to the completed quality counter. Mechanism is honestly NOT_AVAILABLE within this minimal array purpose.

Pure checks (invented arrays only):

```sh
python3 -W error -m docs.plany.gibrid.deep_842.synthetic
python3 -W error -m docs.plany.gibrid.deep_842.execute_pure
```

Both passed. The second runs the complete invented54/162/306 path, checks exactly51 tasks per branch/contrast and unchanged counter, then changes one exposure identity and confirms STOP with no successful receipt. No new approval documents, candidates, metrics trials or model thresholds were added. Existing PLAN.md and adapter.py remain unchanged.
