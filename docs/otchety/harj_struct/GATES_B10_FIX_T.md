# GATES_B10_FIX_T — тесты до правки (тестировщик, 12.11.2026 17:47–17:50 по date)

## T1 — тест выбора λ у S-B10F проходит, на мутанте падает
CHECK: `python3 -W ignore -m pytest tests/test_s18_b10_walk_lam.py -q`
EXPECT: 3 passed (в т. ч. `test_mutation_training_on_full_pool_is_caught`: подмена `vw(P[:-CW.VAL])` → `vw(P)` через monkeypatch даёт непустой список замечаний)
EVIDENCE: `3 passed in 7.15s`, rc 0 (17:46)

## T2 — тест COMP.csv sha падает на текущем коде
CHECK: `python3 -W ignore -m pytest tests/test_s18_b10_eval_comp_sha.py -q -rx` и `… --runxfail -k differs`
EXPECT: 2 passed (контроли), 1 xfailed (strict); без xfail — assert на пустой список замечаний (`AssertionError: []`)
EVIDENCE: `2 passed, 1 xfailed in 20.10s`; `--runxfail`: `E AssertionError: []`, `1 failed` — проверка сообщений не даёт (p_key сверяет только sha NULL)

## T3 — тесты оговорки COMP падают на текущем коде
CHECK: `python3 -W ignore -m pytest tests/test_s18_b10_doc_comp_caveat.py -q -rx` и `… --runxfail`
EXPECT: 2 passed (контроли), 3 xfailed (раздел 3, раздел 4, текст B10-DEC в DEC.csv)
EVIDENCE: `2 passed, 3 xfailed`; `--runxfail`: `3 failed, 2 passed`, не хватает все 5 элементов (M.G4, «красный», идентифицируемость, «о прогнозе F», доля b ≠ 0)

## T4 — прочие tests/test_s18_b10_*.py не затронуты
CHECK: `python3 -W ignore -m pytest tests/test_s18_b10_*.py -q`
EXPECT: прежние 216 passed + новые 7 passed, 4 xfailed; файлы models_v2/, docs/ (кроме этого GATES), data/ не менялись
EVIDENCE: `223 passed, 4 xfailed in 215.19s`; `b10_eval --check` до правок и тесты на tmp_path: sha настоящих COMP/CHECKPOINT до и после равны (`test_control_consistent_sha_of_comp_has_no_problems`)

Реестр: закрыто 4 из 4; ABANDON: 0; pending: 0.
