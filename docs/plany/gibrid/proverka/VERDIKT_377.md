# Independent audit377: PASS

K378-380, own krugi375_377.py implemented and synthetic-tested
before reading author's375-377 implementation. It imports no
author calculation. Each round evaluated only after its REZ
appeared.12,784,731 comparisons, maximum 3.997e-15; maximum
forecast difference 1.041e-17. Original tolerances unchanged.

17 raw OHLC archives are independently read with2014 lower
bound and period cutoff (latest2026-02-03). All51 normalized
input SHA/count records agree with independent111 audit.
Selected r=log(close/open), mean m of OTHER papers with>=12
available, residual r-m. Full51 finite observations on exact
10:00-18:20 grid, separately for selected series.376 does not
need own r if its other-paper mean is available. Zero full
days retained, zero denominator maps to0. No daily-positive
variance or implicit centering filter introduced.

Independent prefix sums compute consecutive disjoint blocks
b1/4/16 on EVERY sliding start:50/44/20 pairs. Pair scores
2sum(A*B)/sum(A*A+B*B). Last h complete days strictly before
origin, insufficient h or age>7 calendar days gives x0;
source_date keeps latest complete day even when x0.

Hierarchical causal ridge: y=clip(RV/base,.125,8)-1, common17,
individual penalty5/22/63. Only tp<t; query needs no rv/tp.
Three x/b/B and protected C*(M*base*exp(B)+D), all keys and
752,043 retained H152_P22 values agree. QLIKE/DM-NW/HLN/Holm,
no2022, RMSE/MAE, years/papers/coverage/registries,54 primary
benchmark pairs(full/no2022), original108 RMSE checks PASS.
36 attempts/18 openings retained. CHANNELS all9 rows agree:
mean|x| and mean|x*b| before clipping sum. DEEP/JOINT separate.

9 synthetic tests PASS: explicit pair enumeration, constant,
rebound/reversal, scale/sign, zero/missing/full grid, others'
mean threshold and self exclusion, own-missing market data,
strict date/h/cold/stale source, future raw-bar and future
label/feature mutation at exact maturity boundary for all k.

After numeric comparison, static author reading confirmed
sliding-window formula and market mean. Added explicit reject
of off-grid timestamp and its negative test. Separate full
input replay confirmed no such bars in any of3periods; no
formula or output changed. CHECK_GRID_375_377.txt records it.

CHECK:
```
python3 docs/plany/gibrid/proverka/krugi375_377.py 377
python3 docs/plany/gibrid/proverka/deep_round_audit.py 377
python3 -m pytest -q tests/gl3v_gibrid/test_krugi375_377_audit.py
```

PASS certifies calculation, not six-goal completion. Adaptive
hypothesis search after full/T2019 remains disclosed; Holm3/9
is not correction for the complete search. Holdout, chapter4,
.claude, dissertation, foreign copies and index unmodified.
No commit.
