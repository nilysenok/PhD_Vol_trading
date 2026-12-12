# Round 50: fixed stress-gated transfer

Three preregistered rules, no selection on disclosures.
All six targets remain unmet. H1/H5 exactly preserve
H44_W75; the target dividend is added only once.

```
h                    1        5        22
period pravilo
T2019  H50_A05 0.265623 0.370067 0.411608
       H50_A10 0.265623 0.370067 0.411608
       H50_A20 0.265623 0.370067 0.411608
full   H50_A05 0.341659 0.617556 0.782372
       H50_A10 0.341659 0.617556 0.740918
       H50_A20 0.341659 0.617556 0.689563
```

REZ.delta_vs_H44_W75 measures transfer against the same
inherited dividend adjustment. REZ.delta uses the base
mixture without dividends; it must not be presented as
the pure transfer effect. BASELINE_COMPARISON includes
both references. COVERAGE.changed counts rows with
positive dividend additions, not all transferred rows.

The full h22 target is met by some fixed candidates;
h1/h5 and the2019 targets remain unmet. Closed sources
are read raw before future-target filtering; market
breadth and median use only complete raw HAR-J K14.
No actual future calendar is used.

The common market excess-stress factor improves full
h22 while preserving2019. It applies strictly to h22:
using long-export availability on short horizons could
reveal the future maturity boundary.

Both periods, year/security metrics, RMSE/MAE, DM-NW
and Holm3/9, and closed benchmarks are saved alongside.
Independent PASS:3760215 comparisons per round,max0;
12 tests;54 benchmark comparisons;36 reference rows.
No retraining, holdout access or dissertation changes.
36 evaluated values;full/2019 three pairs/nine numbers
each. Preregistration commitc58528c5f.
CHECK: python3 -m models_v2.gl3v.gibrid.krug48_50 50 --check
COMPARE: python3 -m models_v2.gl3v.gibrid.krug45_50_comparison 50 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 50 --check
