# Independent fixed opening123 gate check

Status: successful independent execution; parent repeat pending.

Only the already recorded S3h/B20q50 +dv pair was checked. Actual public opening
was not repeated. No other candidate, heldout period or ROOT write was authorized
or performed by this checker. All3 raw and2 saved parquet reads used Arrow upper
exclusive2026-02-04 before loading. Last evaluated session2026-02-03.

Approved retry command:

    PYTHONDONTWRITEBYTECODE=1 python3 /tmp/trend43_gate_prepare/proverka43_gate.py --opened123 --manifest-sha 58e042548354b8da2cfbe44b063f8bb0c59b0073f160f90e6cff9125f9e72e48 --output /tmp/trend43_gate_prepare/result123.json

Actual terminal: session60186 exit0; log run123_retry1.log.
Result SHA c6a80214c80788718f891359754930e0bcf9ba531c75a628a686f58c926d3658.
Manifest58e042548354b8da2cfbe44b063f8bb0c59b0073f160f90e6cff9125f9e72e48;
wrapper ba69de1f615479b019934a5a27ae7910e7156d047fdede6856181653a9affe76.
Frozen source pins checked before and after the successful run. Own algorithms
and independent aggregate formulas do not call production signals/allocator/M.

```
metric                   S3             S4
Sharpe                 .915           .927
calendar return %    16.73353       16.49235
drawdown %          -11.32706      -10.63176
profit days %        53.15294       51.11765
exposure %           40.14706       39.65882
active tickers            17             17
leverage maximum        1.0            1.0
```

Pair shortfall2.0734730674%, set by S4 profit-day share. All17 and active-only
means coincide; no inactive ticker is silently omitted.

Exact comparisons: S3 P max8.881784197e-16, otherG/Gnext/C/E zero; S4 C
max4.336808690e-19, P/G/Gnext/E zero. Independent close and next aggregates
match saved close/next. Original and calendar recorded columns match.
Future perturbations2023-06-01 and2024-06-03 give zero prior-prefix differences
for both strategies' P/G/Gnext/C/E/M and weights.

Signal benchmark uses the actual bounded macro rate. Report Sharpe uses the
saved dissertation rate2022-01-03..2025-12-30; unchanged legacy reindex/ffill/bfill
aligns27 missing sessions, including2026, ending at.21. Rates are not exchanged.

## First failed attempt retained

run123.log and rf_endpoint_run1 preserve manifestf145/source9511 and all3 private
sources. First attempt exit1 before saved reads/own simulations: wrapper wrongly
required report rate through gate END2026-02-03. Raw market had already loaded.
Parent accepted cause, measured synthetic RED1fail7pass and GREEN8pass, and
approved ONLY endpoint guard to require known report source end2025-12-30.
Own helpers2 and canonical source hashes15 remained exact. This corrected a
checker contract error; no strategic mismatch was hidden or tolerance changed.

Parent repeat should use the identical command with only output changed to
/tmp/trend43_gate_prepare/parent_result123.json, an exclusive file.
