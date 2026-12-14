# Independent audit404: PASS

K405-407 matches Gitc716e77e8. Own krugi402_404.py
and7 synthetic tests, no author calculation imported.
Individual REZ and CHANNELS both required before
reading evaluation.12,784,731 comparisons, maximum
3.026e-15; forecast difference max6.939e-18.
Original rtol1e-12/atol1e-14 retained.

17 raw OHLC archives read since2014, filtered by
period cutoff latest2026-02-03.51 normalized source
SHA/count records match prior independent111 audit.
r=log(close/open),m=OTHER-paper mean with>=12 others.
All3 cases require a COMMON complete51-pair grid.
No bar filling, target-eligibility calendar or
future sessions used to construct feature history.

Centers3..47 give45 weights. Before/after medians
use absolute returns on3 neighboring bars excluding
center. D=(after-before)/(after+before),zero if both0.
Weights ONLY central own r-squared, normalized by
sum over45 centers, allzero when denominator0.
Channels:weighted D for negative/positive own r,
and weighted absolute D.402 uses own D,403 market D.
404 uses D_shift[j]=D[(j+22)%45],weights/signs fixed.
This was independent initial interpretation; parent
confirmed prior implementationc4f571c7d before my404
read. Alternative direction never evaluated.

Per-paper/channel previous63 available-day median
excludes current day. Mean h available residuals
strictly before t; insufficient h or age>7days gives0.
Latest available residual source_date retained under
h/stale zeroing,NaT without history. All dates exact.
Second-stage165 ridge shared17/own5,22,63,only tp<t;
RV/base clipped(.125,8) minus1. Protected C*D through
C*(M*base*exp(B)+D), no component re-estimation.

x/b/B/forecast and752,043 retained H152_P22 values/keys
agree. QLIKE/DM-NW/HLN/Holm,no2022,RMSE/MAE,years/
papers/coverage/registries,54 primary pairs(full/no2022)
and original108 RMSE checks PASS.36 attempts/18 openings
retained. All9 CHANNELS rows agree:mean|x|/mean|x*b|.

7 tests PASS: brute local median/weight/shift reference,
zero weights/denominators and excluded center, signs,
full paired grid and others admission, self exclusion,
63-day centering,h/cold/stale dates,future data/targets.
Future raw mutation changes future features for ALL3
models, while past rows remain bitwise unchanged.
DEEP/JOINT numerical verification in separate verdict.

CHECK:
```
python3 docs/plany/gibrid/proverka/krugi402_404.py 404
python3 docs/plany/gibrid/proverka/deep_round_audit.py 404
python3 -m pytest -q tests/gl3v_gibrid/test_krugi402_404_audit.py
```

Only registered card checks. No extra diagnostics,
loss decompositions,forecast selection or new rules.
PASS certifies calculation,not six-goal completion.
Adaptive hypotheses remain disclosed;Holm3/9 does not
cover complete search. Holdout,chapter4,.claude,
dissertation,foreign copies and index unmodified.
No commit or deletion.
