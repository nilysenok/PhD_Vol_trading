# GATES_TA_EVAL — гейты листа TA-EVAL (копия из `GATES_TA.md`; кодер, 14.11.2026 09:59–10:03 по `date`)

## E.G1 — таблицы оценки; Холм с N своего ключа; ключ до таблиц с p; мутации TA-M9, M10 ловятся
CHECK: python3 -W ignore -m models_v2.s18.ta_eval --check
EXPECT: таблицы `S_TA_*.csv` = пересчёту; N Холма = `S.TA.registered.n` (877), m = 10; ключ `S.TA.eval` записан раньше таблиц с p; Σ вкладов лет = Δ (≤ 1e-12); sha выходов (и CHECKPOINT, ALL_TRIALS, ряды) до и после равны; код 0
EVIDENCE: «N Холма 877 / 3459, m = 10; H-TA1 False, H-TA2 False, H-TA3 True, H-TA4 False, LVL True; TA-DEC-5 …» / «S-TA eval --check: ok», rc=0 (10:01). Σ вкладов — `compute()["identity"]` = 1.5e-14 ≤ 1e-12. Мутации TA-M9 («N = строки», «максимум по S.*.registered») ловит `ta_eval_chk.p_stats` (N ≠ ключу, независимый Холм) — тест-мутанты пишет тестировщик (E.G3).

## E.G2 — решение TA-DEC и DX-LVL выведены кодом из таблиц
CHECK: python3 -W ignore -m models_v2.s18.ta_eval --check-dec
EXPECT: TA-DEC пересчитан из таблиц STATS/TABLE/GUARD = записанному; F_lvl — независимая сборка (сдвиг логита π на помесячное среднее, β заморожен); подмена QLIKE S-TA в копии таблицы даёт TA-DEC-5; код 0
EVIDENCE: «S-TA eval --check-dec: ok», rc=0 (10:01)

## E.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_eval*.py -q
EXPECT: все прошли; мутант TA-M9 — в копии
EVIDENCE: pending — тесты пишет тестировщик; промежуточно `tests/test_s18_ta_eval.py` (его файл, ещё пишется) на коде автора: 9 passed (10:03); мутант TA-M9 в копии — на тестировщике

## Реестр
закрыто 2 из 3; pending: 1 (E.G3, владение тестировщика); ABANDON: 0
