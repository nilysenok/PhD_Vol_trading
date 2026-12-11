# Canonical43 stale report — independent read-only review

G1 Localize exact independent failure from parent log.
CHECK: rg -n 'РАСХОЖДЕНИЕ:|FAILED|passed' /tmp/trend43_parent_canonical_pytest.log
EXPECT: only stale CEL_KRUG43; no suppressed science failure.
EVIDENCE: parent log1694 only staleCEL_KRUG43; summary1failed35passed192.91s.

G2 Verify author saved-only diff and root cause before any fix.
CHECK: python3 /tmp/trend43_render_review/semantic_proof.py
EXPECT: source/report boundary identified; no market/strategies/threshold changes.
EVIDENCE: exit0;8 provenance lines/16diff lines, dictionary values equal/allotherbytes exact.

G3 Minimal fix scope confirmed independently.
CHECK: python3 /tmp/trend43_render_review/semantic_proof.py
EXPECT: report-only correction from existing saved artifacts, old tests unchanged;
if production bug, explicit repro to author rather than silent checker waiver.
EVIDENCE: exit0;360source/numericalpins unchanged; forgedprovenance andnonprovenance mutations bothcaught; report-onlyexpectedSHA1ca1ecc1….

No numerical jobs/real market/gate/new variants; ROOT read-only for this role.
