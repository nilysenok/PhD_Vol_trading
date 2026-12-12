# Round 51: predicted session rhythm

Three fixed rules, no selection on disclosures. All six
targets remain unmet.2019 is exactly unchanged for all
three rules because the past-weekend rhythm stays in
the weekday regime. Changes mainly concern2025.

```
h                    1        5        22
period pravilo
T2019  H51_N1  0.265623 0.370067 0.411608
       H51_N2  0.265623 0.370067 0.411608
       H51_N4  0.265623 0.370067 0.411608
full   H51_N1  0.339359 0.616538 0.833046
       H51_N2  0.340810 0.617056 0.833142
       H51_N4  0.341659 0.617556 0.832928
```

The session forecast uses only completed weekends whose
Sunday is strictly before forecast date. Raw K14h1
calendar dates are not filtered by future rv/tp.
T2019 uses its own raw validation2018 and test2019
dates, not the general full run. CALENDAR_DATES and
CALENDAR_MANIFEST store normalized dates and hashes.
The actual target tp never changes.

N1 improves fullh1 .341659 to .339359 and fullh5
.617556 to .616538, while h22 slightly worsens.
N4 does not warm up enough to alter the base.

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
CHECK: python3 -m models_v2.gl3v.gibrid.krug51_53 51 --check
COMPARE: python3 -m models_v2.gl3v.gibrid.krug45_50_comparison 51 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 51 --check
