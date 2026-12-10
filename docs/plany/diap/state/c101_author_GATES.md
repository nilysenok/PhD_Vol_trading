# C101 author gates

G1 Contract before calculation
CHECK: git show 124a31a0d:docs/plany/diap/kartochki/C101.md
EXPECT: six hypotheses and executable definitions fixed
EVIDENCE: complete card read; potential first event distinct from execution quota

G2 Independent synthetic tests
CHECK: python3 -m pytest tests/diap/test_c101_research.py
EXPECT: all pass before six centres are evaluated
EVIDENCE: independent synthetic38PASS, author repeated38PASS in0.94s before historical run

G3 Six centres, controls and accounting
CHECK: python3 docs/plany/diap/krugi/c101_reproduce.py --out NEW_DIR
EXPECT: development only, six outcomes, all runs counted
EVIDENCE: data/run/diap_c101_author_01 exit0; 6centres+2controls,4CSVrows/strategy,25inputSHAunchanged,latest2021-12-30 18:40,all6primaryrefusals

G4 Independent result check
CHECK: independent runner command supplied by checker
EXPECT: signals and financial results agree
EVIDENCE: checker independent02 exit0, all6 signals/positions identical on17tickers; 6metrics+7annual slices match within1.421e-14; author compared saved independent JSON itself, maxdiff1.4210854715202004e-14
