# GATES — S-T-REG / S-T-EVAL, тесты, тестировщик (kodir), 12.11.2026

Задание: `docs/zadaniya/2026-11-12_t_reg_eval_testy.md`; спецификация: `S_T_SPEC.md` разд. 9, 10, 11.2, 11.4. Все тесты — только на копиях в tmp; боевые `ALL_TRIALS.csv`, `CHECKPOINT.json`, `T/`, `data/` не пишутся. Выходы T-EVAL — `S_TL_*` (поправка дирижёра 12.11), `S_T_*` Ж-256 не читаются.

## T1 — тесты t_reg / t_run проходят
CHECK: python3 -m pytest tests/test_s18_t_reg*.py -q
EXPECT: все прошли
EVIDENCE: 56 passed in 1.65s (код 0)

## T2 — тесты t_eval* проходят
CHECK: python3 -m pytest tests/test_s18_t_eval*.py -q
EXPECT: все прошли
EVIDENCE: 39 passed in 4.13s (код 0)

## M12 — мутация T-M12 (реестр после прогноза) ловится
CHECK: копия `<scratchpad>/t_mut_re/m12` (в t_reg.register снят отказ `if pq`), pytest tests/test_s18_t_reg*.py
EXPECT: падают тесты отказа при parquet
EVIDENCE: 6 failed (5 × test_registry_after_forecast_is_refused…, test_honest_detectors_are_clean), 50 passed

## M11 — мутация T-M11 (`t_reg --check` пишет) ловится
CHECK: копия `<scratchpad>/t_mut_re/m11` (check пишет check.log рядом с реестром), pytest tests/test_s18_t_reg*.py
EXPECT: падают тесты «check только читает»
EVIDENCE: 2 failed (test_check_changes_no_file_in_tmp, test_honest_detectors_are_clean), 54 passed. Для `t_eval --check` мутант — подмена `E.compute` внутри теста (test_write_puts_key_before_tables_check_read_only…), ловится.

## M10 — мутация T-M10 (Холм N = строки / максимум по S.*.registered) ловится
CHECK: копии `<scratchpad>/t_mut_re/m10a` (registered_n = максимум по ключам, № 178) и `m10b` (Холм N = len(p), № 103), pytest tests/test_s18_t_eval*.py
EXPECT: падают тесты N Холма
EVIDENCE: m10a — 1 failed (test_registered_n_is_own_key…n178), 38 passed; m10b — 3 failed (test_stats_family_holm_n_868…, test_mut_holm_n_equals_rows…, chk::test_good_world…), 36 passed

## G-bound — боевые файлы не тронуты тестами
CHECK: shasum -a 256 docs/otchety/harj_x1/ALL_TRIALS.csv, CHECKPOINT.json до и после
EXPECT: ALL_TRIALS равен; CHECKPOINT — изменение только чужим писателем
EVIDENCE: ALL_TRIALS sha 118cf94d… до и после. CHECKPOINT: 9afb6b51… → 064e9c46…, mtime 22:19:28 (в ключе S.T.eval появилось `amended` — `t_eval --amend-rename` параллельного кодера); мои тесты работают только в tmp. РУЧНОЙ вывод: изменение не моё.

## T3 — ожидание имени отчёта исправлено (находка 4 проверки): `E.REPORT == "S_TL_REPORT.md"`, не `S_T_REPORT.md` (Ж-256)
CHECK: python3 -m pytest tests/test_s18_t_reg*.py tests/test_s18_t_eval*.py -q
EXPECT: все прошли
EVIDENCE: 97 passed in 4.54s (код 0)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
