# GATES_B10_FIX (kodir, 12.11.2026)

## F1
CHECK: python3 -W ignore -m pytest tests/test_s18_b10_eval_comp_sha.py tests/test_s18_b10_doc_comp_caveat.py -q --runxfail
EXPECT: все прошли
EVIDENCE: 8 passed in 19.63s

## F2
CHECK: python3 -W ignore -m models_v2.s18.b10_eval --check; ... b10_comp --check; ... b10_doc --check
EXPECT: rc 0
EVIDENCE: "S-B10 eval --check: ok", "b10_comp --check: ok", "b10_doc --check: ok"

## F3
CHECK: shasum -a 256 S_B10_{TABLE,STATS,GUARD,CONC,YEARS,SPA,MCS,POWER,PARAMS,SEL}.csv до и после (до: scratchpad/sha_before.txt)
EXPECT: равны
EVIDENCE: diff пуст (SHA_SAME)

## F4
CHECK: python3 -W ignore -m pytest tests/test_s18_b10_*.py -q --runxfail
EXPECT: все прошли
EVIDENCE: 227 passed in 218.01s
