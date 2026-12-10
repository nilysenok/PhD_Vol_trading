# C100 independent checker — before calculation

G1 CHECK: allowed-file duplicate search and contract review.
EXPECT: six precise definitions; near duplicates disclosed.
EVIDENCE: reviewed161allowlisted setka files; no exact six repeats found; S6-2 near C32S6 G2 anchored VWAP on volume event and C52 fixed14:00 anchor. Ambiguities resolved by card addendum commit c10c9c791 before calculation.

G2 CHECK: python3 -m pytest tests/diap/test_c100_research.py -q
EXPECT: six known event fixtures, nextbar execution, future corruption and injected wrong rules caught.
EVIDENCE: initially32 passed. Full independent calculation then found first-cross errors S5-2/S6-2 and extra med>0 in anchor. Three synthetic regressions reproduced these. Author identified same wording in S6-3; fourth regression reproduced it too. After author's fixes all36tests passed in0.88s. Historical tests untouched; wrong first author calculation retained separately.

G3 CHECK: python3 docs/plany/diap/krugi/c100_independent.py --out /tmp/diap_c100_independent_03 --author data/run/diap_c100_author_02/result.json
EXPECT: own six signals and own daily book agree with author; only<=30.12.2021.
EVIDENCE: exit0; PASS six independently generated signals and executed positions, all17tickers. Own six metrics and seven yearly slices for each centre match author02, maximum absolute delta2.842170943040401e-14. Author uses own nextbar implementation; checker independently writes all six signals, execution and daily book. Only final metric formulas shared.

No strategy calculations until parent's contract commit.
