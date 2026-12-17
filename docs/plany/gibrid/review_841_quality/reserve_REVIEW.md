# Independent literal QUALITY841 mathematical preparation

PASS for the metric/decision component only. No actual source, HEAD array,
Y, reference forecast or quality payload was read. Integrated caller/guard
review and later actual HEAD verification/authorization remain separate.
No counter was incremented.

The reference is literal independent Python math; it imports no production
metric implementation. It preserves positive-target masking, target-zero
counts, every original name and each name's denominator. QLIKE is the mean
of 17 name means; RMSE is the mean of 17 name root mean squared errors;
MAE is the mean of 17 name mean absolute errors. Uncovered names fail,
rather than silently reducing M17. Invalid forecasts on masked cells also
fail. Toy fixtures distinguish M17 from pooled-cell averaging.

There are exactly 24 rules: the full prior 840 set of 20, including B,
plus A841/L841/S841/K841. S841 must beat all 22 non-B competitors, including
S840. The same nine names must beat every competitor on the original
1/17-scaled annual ticker contributions. A fixture gives each competitor
nine winning names but only one common winner; it correctly fails.

Strict 1e-12 QLIKE and breadth boundaries, 3/4 and 9/12 warm-quarter
thresholds, outer/support failures and RMSE/MAE equality/breach are tested.
All fallback names remain scored. Counter/protocol constants are unchanged:
54*24 = 1,296 planned ledger rows, counter 227,246 to 228,542 only after
an actual complete release receipt, never from this preparation.

A separate comparison wrapper invokes the production scorer on invented
arrays and compares all 24 metrics, ticker contributions, daily contrasts
and six decisions against the independent reference. Its synthetic ledger
contains 1,296 rows; this is not 1,296 new historical evaluations. The
production metric is used only as the compared implementation, never as
the independent reference. Both -W error checks passed.

Check: `python3 -W error -m docs.plany.gibrid.review_841_quality.reserve_check --check`.
