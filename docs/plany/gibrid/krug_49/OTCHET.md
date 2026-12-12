# Round 49: fixed stress-gated transfer

Three preregistered rules, no selection on disclosures.
All six targets remain unmet. H1/H5 exactly preserve
H44_W75; the target dividend is added only once.

```
h                    1        5        22
period pravilo
T2019  H49_B50 0.265623 0.370067 0.411827
       H49_B75 0.265623 0.370067 0.411608
       H49_B90 0.265623 0.370067 0.411608
full   H49_B50 0.341659 0.617556 0.655458
       H49_B75 0.341659 0.617556 0.654932
       H49_B90 0.341659 0.617556 0.658637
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

B75/B90 preserve2019 h22 exactly while improving full.
B75 gives full .654932 and extended .654832, compared
with H44_W75 .832928 and .832446 respectively. No
rule is selected after reading these values.

Both periods, year/security metrics, RMSE/MAE, DM-NW
and Holm3/9, and closed benchmarks are saved alongside.
Independent PASS:3760215 comparisons per round,max0;
12 tests;54 benchmark comparisons;36 reference rows.
No retraining, holdout access or dissertation changes.
36 evaluated values;full/2019 three pairs/nine numbers
each. Preregistration commitc58528c5f.
CHECK: python3 -m models_v2.gl3v.gibrid.krug48_50 49 --check
COMPARE: python3 -m models_v2.gl3v.gibrid.krug45_50_comparison 49 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 49 --check
