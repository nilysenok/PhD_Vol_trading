# Independent audit385: PASS

K387-389 matches Gitcb2c7dbf9. Own krugi384_386.py and
tests implemented before author reading. Author module
never imported. Each round evaluated only after its REZ.
12,784,731 comparisons, maximum 2.110e-15; maximum
forecast difference 1.388e-17. Original tolerances unchanged.

Independent381 contrasts from raw66 panel, full17 valid
calendar since2014: finite RV>0,0<=jump<=RV; prior22-day
median V. y381=log1p((RV-jump)/V),382=log1p(jump/V),
383=log(RV/V) minus same-day market median. D1=y-M4,
D2=M4-M16,D3=M16-M64. All input/output D calendars
checked identical; no grid derived from future targets.

384:382->381,385:381->382,386:383->382. Direct matrix
calculation uses252 endpoint pairs, X=D_input(s-h),
Y=D_output(s), all endpoints strictly before t.
R=solve(I+X.T@X,X.T@Y), forecast=R.T@D_input(last).
Cross-channel terms retained; no diagonal approximation,
no transpose reversal, no bound378. Need all252 pairs;
age>7 or warmup gives x0, retains latest source_date.

Second stage independent165 causal ridge: clipped
RV/base ratio(.125,8) minus1; shared17 and own k5/22/63.
Only mature tp<t. Protected C*(M*base*exp(B)+D).
x/b/B/forecast and source_date agree;752,043 retained
H152_P22 values/keys unchanged. QLIKE/DM-NW/HLN/Holm,
no2022, RMSE/MAE, years/papers/coverage/registries,
54 primary pairs(full/no2022), original108 RMSE PASS.
36 attempts/18 openings retained. CHANNELS all9 rows:
mean|x| and mean|x*b| before clipping sum agree.

8 tests PASS: direct inverse/outer-sum reference on
multiple dates/h; direction asymmetry, cross-channel
transfer, exact252 pair threshold, same-date exclusion,
cold/stale source, matching calendars, full17 validity,
per-paper unit scaling, future matrix values/calendar
removal, future target mutation in second stage(all k).
Initial future-mutation exact-equality test exposed C/F
memory layout changing BLAS summation by1.39e-17. Inputs
now explicitly C-contiguous; exact mutation test passes,
no tolerance relaxation. Initial log retained. Only after
all own numerical comparisons was author's matrix/time
index implementation read statically; it agrees.

DEEP and JOINT checked separately; no new forecasts or
openings in diagnostics. See VERDIKT_DEEP_384_386.md.

CHECK:
```
python3 docs/plany/gibrid/proverka/krugi384_386.py 385
python3 docs/plany/gibrid/proverka/deep_round_audit.py 385
python3 -m pytest -q tests/gl3v_gibrid/test_krugi384_386_audit.py
```

PASS certifies calculation, not six-goal completion.
Adaptive hypotheses remain disclosed. Holm3/9 does not
cover complete search. Holdout, chapter4,.claude,
dissertation, foreign copies and index unmodified.
No commit.
