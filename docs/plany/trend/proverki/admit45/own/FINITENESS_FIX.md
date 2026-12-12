# Own comparator nonfinite correction

Parent review found inherited max(0.,NaN) suppressed NaN differences.
Confirmed unchanged peer test: 6 failed,12 passed in 0.33s.
Before code and manifest retained in before_finiteness_fix/.

Minimal own-checker fix: compare rejects all nonfinite P/G/Gn/C/E/scale
before subtraction; recorded pos/g_close/g_next/cost/entries/scale too.
No imputation, production changes, test edits or market reads.
Same peer test after fix:18 passed in0.23s.
Independent repeated GREEN/source peer still required before metadata freeze.
Numeric admission GO remains separate and not yet granted.
