# C100 author gates

G1 Contract before calculation
CHECK: git show c10c9c791:docs/plany/diap/kartochki/C100.md
EXPECT: six hypotheses and executable definitions fixed
EVIDENCE: read complete additions, implementation follows them

G2 Independent synthetic tests
CHECK: python3 -m pytest tests/diap/test_c100_research.py
EXPECT: all pass before six centres are evaluated
EVIDENCE: 36 passed in 0.87s; first-cross and zero-slot-median defects caught and fixed before accepting results

G3 Six centres, controls and accounting
CHECK: python3 docs/plany/diap/krugi/c100_reproduce.py --out NEW_DIR
EXPECT: development only, six outcomes, all runs counted
EVIDENCE: author_01 and corrected author_02 exit0; 6 centres + 2 controls each; 8 rows per strategy; latest2021-12-30 18:40, input hashes unchanged, all6 primary refusals

G4 Independent result check
CHECK: independent runner command supplied by checker
EXPECT: signals and financial results agree
EVIDENCE: checker independent03 exit0; all6 signals/positions identical on17tickers; 6 metrics +7 annual slices per centre agree within2.84e-14 (c100_verdict.md)
