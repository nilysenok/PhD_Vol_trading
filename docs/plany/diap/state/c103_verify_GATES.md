# C103 saved-artifact verifier — separate post-RUN work

No changes to frozen execution source or recorded provenance. Parent
authorized this leaf after successful RUN; no third model replay.

V1 CHECK: python3 docs/plany/diap/krugi/c103_verify_saved.py --check
EXPECT:8 START/8 SUCCESS, one fixed run, expected60 author artifacts;
source/card/fact/code closure/selected original+normalized data hashes match.
EVIDENCE: exit0, PASS8START/8SUCCESS,60authorSHA,516peerSHA,37sourceSHA;
bounded selected original/normalized data/view hashes match. Goals exactly
match card values and git883865d00; goals SHA2894f1c38f34879663a720825b007f9523a9b150dfe0c4df1411608a70fe65e0.

V2 CHECK: same command.
EXPECT: main positions/book/trades/6metrics/years/R1/R2/measure/W5 agree;
trace clocks/fees/warmup and fits metadata pass; no E/events/models import.
EVIDENCE: exit0, main saved-day/trade metrics, years,R1/R2,measure,W5 and
six primary-gate outcomes match;554919 fit metadata rows checked.
131BOOK artifact SHA and3trace SHA pass, six persisted ranking/count/
without-best5-day books agree. No E/events/models/execution import and
no raw-price-PnL replay; no writes/new attempts/restoration.

V3 CHECK: same command.
EXPECT: AUX6/year/R1/R2/measure from saved days agree; AUXcut W5 matched
to sealed independent scalar evidence, not claimed persisted rank journal.
Reference E-child W5 is explicitly historical scalar, not independently
matched to whole-series W5. Control positions explicitly use sealed peer
arrays because author persisted control SHA, not full position arrays.
EVIDENCE: exit0; AUX6/year/R1/R2/measure/W5 match sealed independent
scalar records for three cut views; reference-childW5 intentionally not
matched to whole-series W5. Control arrays read only from declared sealed
peer files and exactly match author f8 SHA. Boundaries printed in CHECK.

V4 CHECK: checker review and parent personal repeat.
EXPECT: documented scope/gaps; no missing-output restoration or writes.
EVIDENCE: checker personally repeated exit0 and structural read-only review
PASS. Parent personally ran c103_verify_saved.py --check with output at
/tmp/diap_c103_parent_saved_check.log, exit0:8/8,60/516/37,554919,131/3,
all6gatesPASS; scope limitations explicitly printed. Closed4/4.
