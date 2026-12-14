# Independent audit410: PASS

K411-413 matches Git681fc41e4. Own krugi408_410.py
and8 synthetic tests before author reading. Author
calculation never imported. Individual REZ+CHANNELS
required before evaluation.12,784,731 comparisons,
maximum 2.221e-16; forecast difference max3.470e-18.
Original rtol1e-12/atol1e-14 retained.

17 raw OHLC archives since2014, filtered by period
cutoff latest2026-02-03.51 normalized SHA/count records
match prior111 audit. Union calendar uses ANY regular
grid bar of ANY paper. Adjacent UNION dates required,
not adjacent own complete days. Both own51-bar grids,
positive finite open/close,exact10:00-18:20 grid,<=7days.
Missing/partial own day cannot be bridged. At least13
eligible papers per day. No future target availability
calendar used to select features.

IRAO prev<2015-01-20<=current excluded before price guard;
VTBR raw prices unchanged. Guard opening/prior-end-close
is INCLUSIVE[0.1,10], one tenth lower bound, enforced
before coverage13 and new loss calculations. All3 periods
passed independent guard. g=log(open0/priorclose50),
a=log(close5/open0),b=log(close50/close5).408 own gap/
morning/cross proportions,409 sign-conditioned g*b and
a*b,410 median-other g plus residual and continuation.
410 uses leave-one-out MEDIAN,not mean or self-inclusive.
Original V0 sets ALL channels0 even if market median!=0.

Previous63 available-day median excludes current day;
last h residuals strictly before origin. Insufficient h
or age>7days gives0,latest residual source_date retained,
NaT without history. All source_date exact.165 ridge:
shared17/own5,22,63,only tp<t,clip(RV/base,.125,8)-1.
Protected C*D through C*(M*base*exp(B)+D).

x/b/B/forecast and752,043 retained H152_P22 values/keys
agree. QLIKE/DM-NW/HLN/Holm,no2022,RMSE/MAE,years/
papers/coverage/registries,54 primary pairs(full/no2022)
and original108 RMSE checks PASS.36 attempts/18 openings
retained. All9 CHANNELS rows agree:mean|x|/mean|x*b|.

8 tests PASS: formula/sign/V0 and market exclusion,
median vs mean,union calendar/missing/partial days,
7-day pause/coverage,IRAO/VTBR guard order,[.1,10]
boundaries including undercoverage case,close5/close50,
future raw changes and strict mature-target updates.
Future raw mutation changes future features of ALL3,
past rows remain bitwise unchanged. After own numeric
comparison,static author inspection confirmed these
boundaries and formulas,including old2015 transitions.

DEEP/JOINT and REVIEW_140 for410 verified separately.
Only registered checks,no added diagnostics/decompositions.

CHECK:
```
python3 docs/plany/gibrid/proverka/krugi408_410.py 410
python3 docs/plany/gibrid/proverka/deep_round_audit.py 410
python3 -m pytest -q tests/gl3v_gibrid/test_krugi408_410_audit.py
```

Full shared protocol:CHECK_408_410.txt. PASS certifies
calculation,not six-goal completion. Adaptive search
remains disclosed;Holm3/9 does not cover complete search.
Holdout,chapter4,.claude,dissertation,foreign copies and
index unmodified. No deletion or commit.
