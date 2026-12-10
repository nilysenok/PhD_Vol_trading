# C102 independent check, before strategy calculations

G1 CHECK: full review C102b805ac5d2; agree lifecycle API.
EXPECT: cap calendar-only, priority over pending, frozen parameters, six causal rules.
EVIDENCE: card read; simulate->position,ledger,campaigns agreed; author tests not edited. New own paths checked absent before creation.

G2 CHECK: python3 -m pytest tests/diap/test_c102_research.py -q
EXPECT: six known lifecycles, nextopen/cap/v0/frozen-state/fees/future corruption and injected faults.
EVIDENCE:46 passed in1.28s. Independently repeated by audit and parent before historical permission. Covers all6known lifecycles; cap weekdays/missing10:00/missingday/v0/pendingbuy+sell/future-independence; frozenNaN; rightedge; real financial I.v_dni partial+gap+div+fees vs hand calculation and own book; one trade series; samebar/currentATR/futurevolume/frozenATR/partialfees/cap mutations; FIFO K/P_ref; durable STARTbeforecallback+ERROR/INTERRUPTED+fsync, preserveSUCCESS,readonlycheck; selected-only development digest and bounded readers.

G3 CHECK: python3 docs/plany/diap/krugi/c102_independent.py --out data/run/diap_c102_independent_parent_guarded_01 --author docs/plany/diap/krugi/c102_result.json
EXPECT: independently generated positions/book agree, only<=30.12.2021.
EVIDENCE: own replay exit0 PASS; all102full position f8 array SHA256 match author. Six main metrics, seven years,R1/R2,without_best5/removedcount,deviations/mera all match, maxdelta7.105427357601002e-15. Own positions/days/metrics persisted115artifacts under data/run/diap_c102_independent_01; manifestSHA e968bbc20654b2f117b7b2089dd1342a4293145b14b88373aa5c86fca108375a. No2022+data and no new parameter values.

Historical strategy calculations forbidden before G2PASS.

Post-run guard review: same formulas, output mkdir now exist_ok=False.
Negative tests for C100/C101/C102 refuse existing out before data read,
preserve sentinel proof. Final suite49PASS1.29s. Original C102 executed
source captured before guard, matches its original manifest sourceSHA;
guard_addendumSHA37bf62bac1a233621f81a9955b08502c57fe3d74b9d3c72134b502dc4ca9893b.
