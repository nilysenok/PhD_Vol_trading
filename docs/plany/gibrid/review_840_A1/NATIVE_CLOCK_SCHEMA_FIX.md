# Independent native clock checker correction after PROCESS_STOP0

The first authorized independent process replay read historical raw RV and
process artifacts and checked full2015Q1 h1/h5/h22. It then stopped at the
additional date-only native-label assertion; PROCESS_STOP0.json/.txt remain
unchanged. No A1 head fitting, head response Y/LJ, current losses or quality
were read. This correction is AFTER authorized process exposure, not a
before-all-data amendment. The A1 procedure, HP and primary77 files are intact.

Code evidence: own_lj_core.replay first restricts panel to original block.end
and calls pair591.labels. The latter requires a personal origin key at s and
ix+h within that restricted personal axis. Otherwise its v_h is NaT. Native
label metadata is therefore not the general all-civil strictly-after target
projection. Neither RV quality nor head readiness causes this v censoring;
mask19 is a later separate condition.

The erroneous checker used full-endpoint dates and filled civil targets even
for personal origins absent from the source. Its exact bytes are retained in
process_verify_before_native_clock.py, SHA
dcb4e1487b9ef7ec9f3f3bb72be79c0afdf8ab61646bd5c0b0c90b5558a0fbd3.
The original framework binding is separately retained. The corrected helper
uses only raw date keys<=original block.end, requires personal origin presence
and selects strict ordinal ix+h; all other cells must be NaT. It reads no RV
labels. The generic civil target helper and all-civil point forecast law are
unchanged. The caller now invokes this native-specific helper only for the
native warm-label DATE audit; all numerical comparisons retain their limits.

Independent artificial fixtures test absent personal origins and right
censoring at h1/h5/h22 against pair591.labels on invented constant values.
The pure process6/2 fixture and fake whole108/hash/scope guards are repeated.
The same original root process grant and four SHA pins are retained; actual
replay retry requires root's separate explicit command after checker freeze.
No automatic retry, primary rewrite, source mask change or tolerance change.
