# ALL990 diagnostic: independent actual result

Literal replay PASS; source equality remains FALSE. Under the separate diagnostic
root grant, 3334 full past-window maps and all 990 frozen standalone comparisons
were independently rebuilt. Every per-key support/value/canonical-hash detail and
all prefix fingerprints match the primary report. There are 157 support-mismatch
keys, 161 bank-only observation dates, no standalone-only dates and no unequal
shared values. The 14424 shared dates match exactly in Decimal.

The independent checker made 64246 past-only Decimal conversions. All six future
nonmissing cells remain in the original trace; none was converted. No production
source states, models, targets, forecasts or new HTTP were used. Both prior failed
criteria and artifacts are retained. Diagnostic completion grants no source-semantic,
source-model, predictor or whole-bank admission.

A separate date-only addendum describes the discrepancy: VIX has 78/495 mismatched
keys with 80 additional dates, VXV 79/495 with 81. Seventy-eight vintages coincide.
Additional observations lie 0,1,2,3 calendar days before vintage with counts
93,32,32,4 respectively. These are descriptive dates, not a chosen lag, endpoint
preference or inferred provider mechanism.

Reproduce the numeric diagnostic with the same frozen root grant:
`python3 -W error -m docs.plany.gibrid.source_alfred_bulk_civil_forensic_v2_review.actual --grant docs/plany/gibrid/source_alfred_bulk_civil_forensic_v2/ROOT_FORENSIC_GRANT.json --check`.
The date-only addendum is `patterns --check` in the same package.
