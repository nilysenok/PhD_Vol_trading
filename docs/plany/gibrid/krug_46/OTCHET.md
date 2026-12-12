# Round 46: causal cross-horizon transfer

Three fixed candidates, no selection on full or 2019.
All six targets remain unmet. H1/H5 exactly preserve
H44_W75, including one target-specific dividend layer.

```
h                        1        5        22
period pravilo
T2019  H46_EXP     0.265623 0.370067 0.419321
       H46_INV     0.265623 0.370067 0.420030
       H46_SQUARED 0.265623 0.370067 0.422365
full   H46_EXP     0.341659 0.617556 0.728343
       H46_INV     0.341659 0.617556 0.713830
       H46_SQUARED 0.341659 0.617556 0.721226
```

REZ.delta compares with the 25/75 mixture WITHOUT the
inherited dividend layer. This is not the transfer
effect. BASELINE_COMPARISON compares both references,
including delta_H44_W75 with the identical dividend.
No original REZ entries have been changed.

Raw short-horizon f is read before filtering future
rv/tp. Market statistics use only full raw HAR-J K14,
not LightGBM h22 whose export drops some future targets.
All target dividend additions are computed once at the
target horizon; an h5 dividend is never copied to h22.
The weekday approximation and status information rules
remain as preregistered.

Both periods and the separate2019 test are in REZ.
Year/security metrics, RMSE/MAE, DM-NW/Holm3/9, and
three closed benchmarks are saved alongside it.
Independent audit PASS:3008172 comparisons per round,
maxdiff0;11 tests and54 benchmark comparisons passed.
Future-target and future-source mutations preserve past
forecasts. No holdout access or component retraining.
36 evaluated values; full/2019 three pairs/nine numbers
each. Preregistration commit361a9ff39.
CHECK: python3 -m models_v2.gl3v.gibrid.krug45_47 46 --check
COMPARE: python3 -m models_v2.gl3v.gibrid.krug45_50_comparison 46 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 46 --check
