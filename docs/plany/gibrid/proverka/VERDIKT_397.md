# Independent audit397: PASS

K399-401 matches Git8d3b4d84c. Own krugi396_398.py and
7 tests, no author calculation imported. Individual
REZ and CHANNELS both required before evaluation.
12,784,731 comparisons, maximum 5.552e-17; maximum
forecast difference 1.085e-19. Original tolerances unchanged.

17 raw OHLC archives read with2014 lower bound and
period cutoff latest2026-02-03. All51 normalized source
SHA/count records match prior independent111 audit.
Finite positive prices, low<=open/close<=high, unique
exact10-minute grid10:00-18:20 independently verified.
Z=(close==open),F=(high==low),R=Z-F; R remains0/1.

396 frequencies F/R and last17Z minus first17Z.
397 adjacent-indicator mean(50 pairs) minus k(k-1)/2550.
398 own F/R/Z minus others' per-bar mean, at least12
others in EVERY bar. Other papers admitted per-bar,
not conditioned on having a complete day. Each own
series requires51 complete bars; no missing-bar filling.

For each daily channel/paper subtract previous63-day
median excluding today; before63 predecessors no
available residual. Last h available residuals strictly
before t, insufficient h or age>7days gives x0. Latest
available residual date retained even under h/stale
zeroing,NaT without history. All source_date exact.

Independent165 ridge shared17/own5,22,63; outcomes only
at tp<t, clipped RV/base ratio(.125,8) minus1. Protected
C*(M*base*exp(B)+D), no component re-estimation.
x/b/B/forecast and752,043 retained H152_P22 values/keys
agree. QLIKE/DM-NW/HLN/Holm,no2022,RMSE/MAE,years/
papers/coverage/registries,54 primary pairs(full/no2022)
and original108 RMSE checks PASS.36 attempts/18 openings
retained. CHANNELS all9 rows agree:mean|x|/mean|x*b|.

7 tests PASS: exact indicators/bounds, permutation
counts and exhaustive two-one placements, missing grid,
self exclusion and per-bar admission of incomplete
others,63 strictly previous days,h/warmup/stale dates,
future raw indicators and target mutation at tp==t.
Future indicator tests use nonzero past signals for
ALL3 models, avoiding a vacuous zero-input check.

DEEP/JOINT checked separately, including numerical
rounding qualification for396. See joint verdict.
Only card-prescribed checks; no added loss categories,
exploratory diagnostics or new model selection.

CHECK:
```
python3 docs/plany/gibrid/proverka/krugi396_398.py 397
python3 docs/plany/gibrid/proverka/deep_round_audit.py 397
python3 -m pytest -q tests/gl3v_gibrid/test_krugi396_398_audit.py
```

PASS certifies calculation,not six-goal completion.
Adaptive hypotheses remain disclosed;Holm3/9 does not
cover complete search. Holdout,chapter4,.claude,
dissertation,foreign copies and index unmodified.
No commit.
