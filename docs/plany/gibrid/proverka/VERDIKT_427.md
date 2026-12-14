# Independent audit427: PASS

K429-431 verified against Git; source commit/SHA in
CARD_426_428_CHECK.json. Own krugi426_428.py and7 tests
before author reading. Author module never imported.
Individual REZ and CHANNELS both required before
reading evaluation.12,784,731 comparisons, maximum
1.111e-16; forecast difference max3.470e-18.
Original rtol1e-12/atol1e-14 retained.

Input: independently reconstructed and frozen-checked
H152_P22 of EACH separate period. Earlier g5 for target
h1/h5,g22 for h22. Inner match on ticker,u=tp, with
strict date_g<date_1<u,RV agreement and positive F/RV.
No match changes no OWN state; no query/metric rows
removed. Every actually matched input date was also
checked BEFORE valid-pair filtering on all9period/h
cells: CHECK_SOURCE_DATES_426_428.txt. Thus author's
fail-closed chronology guard and own pure valid-pair
filter give the same actual domain. Duplicate keys fail.

R=clip(log(F1/Fg),-2,2),S=clip(log(RV/F1),-2,2).
426 uses R,427 S,428 own-paper past projection on(1,R),
ridge identity on BOTH coefficients. Current pair u
is not in either normal equation before residual
S-b0-b1R is fixed/clipped. Empty coefficients0.
This is one-variable projection,not full innovation.

All3 update on u,not earlier date_1. EMA from0,
alpha=1/sqrt(1+h) of target h,not source g. No pair:
own U carries forward; other papers may still change
common channels. Union u clock,asof u<t,firstNaT/0.
Median OTHER16,own minus median,product. No7-day
staleness cutoff or63-day centering added. source_date
is union-state date,not necessarily own last update.

Second-stage165 uses own h/mature tp<t,shared17 and
k5/22/63;apply186 protects C*D. All x/b/B/forecast,
source_date,752,043 retained H152_P22 values/keys agree.
QLIKE/DM-NW/HLN/Holm,no2022,RMSE/MAE,years/papers,
coverage/registries,54 primary pairs(full/no2022) and
original108 RMSE checks PASS.36 attempts/18 openings
retained. All9 CHANNELS rows agree before B clipping.

7 tests PASS: matching/missing/strict dates/RV/clips,
manual projection and identity penalty,EMA memory by h,
paper isolation/day order,strict union u/cold/missing,
future values/removal and second-stage maturity.
After independent numerical comparisons,author code
read statically; projection/time direction agrees.

428minus427: all36 period/h/k M17 differences agree
with krug_428/CONTRAST.csv. Only this registered contrast,
no added metrics or slices. Independent artifact:
CONTRAST426_428.csv. DEEP/JOINT separate verdict.

CHECK:
```
python3 docs/plany/gibrid/proverka/krugi426_428.py 427
python3 docs/plany/gibrid/proverka/krugi426_428.py 427 428
python3 docs/plany/gibrid/proverka/deep_round_audit.py 427
python3 -m pytest -q tests/gl3v_gibrid/test_krugi426_428_audit.py
```

Only registered checks. No extra diagnostics,new rule
selection,deletion,commit or index mutation. Other
series' precision fixes untouched. PASS certifies
calculation,not six-goal completion. Adaptive search
remains disclosed;Holm3/9 does not cover complete search.
Holdout,chapter4,.claude,dissertation and foreign copies
unmodified; forbidden data not opened.
