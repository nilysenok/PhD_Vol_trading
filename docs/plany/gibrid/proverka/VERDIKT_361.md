# Independent audit 361: PASS

K363-365, own krugi360_362.py and krugi360_362_early.py.
15,040,860 comparisons, maximum difference 0. All periods,
horizons and rules. 752,043 retained H152_P22 values/keys
unchanged. Source dates and early_group exactly agree.

Training and selection are separately independently checked:
18 decisions, 4,284 used table scalars, max validation error
1.110223e-16, max C/P/S error7.549517e-15, unchanged tolerance.
CHOICE equals Git9627994b0. Evaluation admitted individually
by parent only after early audit. See EARLY verdict/check.

Group histories start2014. States0..2 for360,0..3 for361/362.
Market361 requires all17 valid; personal362 uses
2*int(jump>0)+int(rsv_neg>rv/2). Strict previous observation;
more than7 calendar days gives -1, preserving source_date.
-1 contributes to global and unconditional paper prior but
is excluded from other groups. It uses C0/P0/S0, zero x.

Frozen verified means: group shrink17, paper shrink22.
Positive-only denominator for jump size; all rows for C/P.
Cap R at8 during training only; validation QLIKE uncapped.
Both date/tp constrained in train/validation. Strict active.
No component retraining. Conditional tables are frozen.

P5 fixed transfer; P22 global causal intensity; P63 own
causal intensity with current global prior. Target tp<t,
not tp<=t. Clipped u before a*u. Protected dividend C*D.
Synthetic future mutation, exact boundaries, missing market,
zero jumps, cold start and disabled features are tested.
CHANNELS mean|x|, mean|x*a| before clip(u), all9 rows agree.
Full metrics/DM-NW/HLN/Holm, no2022, RMSE/MAE, years/papers,
coverage, 54 benchmark rows, original108 RMSE and registries
agree.36 attempts/18 openings retained, including duplicates.

21 tests PASS (8 new,6 trust,5 DEEP,2 review). Exact log-step
boundary checked on all1530 frozen table rows; no real changes.
See LOG_STEPS and separate diagnostic verdicts/checks.

CHECK:
```
python3 docs/plany/gibrid/proverka/krugi360_362.py 361 --run-admitted
python3 -m pytest -q tests/gl3v_gibrid/test_krugi360_362_audit.py
```

PASS certifies calculation, not six-goal completion. Adaptive
hypothesis search after full/T2019 remains disclosed; Holm3/9
is not correction for the complete search. Holdout, chapter4,
.claude, dissertation, foreign copies and index unmodified.
No commit.
