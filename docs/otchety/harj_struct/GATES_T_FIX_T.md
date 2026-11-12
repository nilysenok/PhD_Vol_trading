# GATES S-T-FIX-T (тестировщик, 12.11.2026)

| гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `python3 -W ignore -m pytest tests/test_s18_t_walk_cli.py -q` | все passed (метки xfail сняты после правки автора) | passed (в сумме G4) |
| G2 | `python3 -W ignore -m pytest tests/test_s18_t_eval_name.py -q` | все passed | passed (в сумме G4) |
| G3 | `python3 -W ignore -m pytest tests/test_s18_t_doc_fix.py -q` | все passed | passed (в сумме G4) |
| G4 | все три файла вместе | 0 failed, 0 xfail | 11 passed in 2.20 s (12.11) |

История: до правки автора — 5 passed, 6 xfailed (strict).
