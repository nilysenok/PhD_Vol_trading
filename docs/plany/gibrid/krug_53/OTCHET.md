# Round 53: predicted session rhythm

Three fixed rules, no selection on disclosures. All six
targets remain unmet.2019 is exactly unchanged for all
three rules because the past-weekend rhythm stays in
the weekday regime. Changes mainly concern2025.

```
h                    1        5        22
period pravilo
T2019  H53_N1  0.265623 0.370067 0.411608
       H53_N2  0.265623 0.370067 0.411608
       H53_N4  0.265623 0.370067 0.411608
full   H53_N1  0.343251 0.617455 0.832831
       H53_N2  0.341659 0.617556 0.833090
       H53_N4  0.341659 0.617556 0.832979
```

The session forecast uses only completed weekends whose
Sunday is strictly before forecast date. Raw K14h1
calendar dates are not filtered by future rv/tp.
T2019 uses its own raw validation2018 and test2019
dates, not the general full run. CALENDAR_DATES and
CALENDAR_MANIFEST store normalized dates and hashes.
The actual target tp never changes.

Only the projected date for the dividend term changes.
Settlement dates remain weekdays. N1 worsens fullh1
.341659 to .343251; N2/N4 have little impact.
No actual future trading schedule is observed.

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
CHECK: python3 -m models_v2.gl3v.gibrid.krug51_53 53 --check
COMPARE: python3 -m models_v2.gl3v.gibrid.krug45_50_comparison 53 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 53 --check
