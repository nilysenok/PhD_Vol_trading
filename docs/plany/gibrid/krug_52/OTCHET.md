# Round 52: predicted session rhythm

Three fixed rules, no selection on disclosures. All six
targets remain unmet.2019 is exactly unchanged for all
three rules because the past-weekend rhythm stays in
the weekday regime. Changes mainly concern2025.

```
h                     1        5        22
period pravilo
T2019  H52_BOTH 0.265623 0.370067 0.411608
       H52_FRI  0.265623 0.370067 0.411608
       H52_MON  0.265623 0.370067 0.411608
full   H52_BOTH 0.341336 0.617452 0.832547
       H52_FRI  0.341935 0.617454 0.832538
       H52_MON  0.341060 0.617555 0.832937
```

The session forecast uses only completed weekends whose
Sunday is strictly before forecast date. Raw K14h1
calendar dates are not filtered by future rv/tp.
T2019 uses its own raw validation2018 and test2019
dates, not the general full run. CALENDAR_DATES and
CALENDAR_MANIFEST store normalized dates and hashes.
The actual target tp never changes.

Monday and Friday corrections apply only in the
all-days regime, with minimum170 mature observations;
unwarmed cells preserve multiplier1. Friday helps
longer horizons but harms h1; Monday helps h1 slightly.

REZ.delta_vs_H44_W75 and BASELINE_COMPARISON compare
with the inherited dividend adjustment. COVERAGE.changed
counts positive dividend additions, not total changes.
Both periods, years, securities, RMSE/MAE, DM-NW/Holm3/9
and all three closed benchmarks are saved alongside.
Independent PASS:3760215 comparisons per round;maxdiff
4.34e-19 or below;20 tests;54 benchmark comparisons.
Optional projected_date in the older status engine
preserves its default behavior;21 backward tests passed.
36 evaluated values;full/2019 three pairs/nine values
each. Preregistration commitdc580e29d. No retraining,
holdout access, or dissertation changes.
CHECK: python3 -m models_v2.gl3v.gibrid.krug51_53 52 --check
COMPARE: python3 -m models_v2.gl3v.gibrid.krug45_50_comparison 52 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 52 --check
