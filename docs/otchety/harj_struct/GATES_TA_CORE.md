# GATES_TA_CORE — лист TA-CORE (копия C.G1–C.G5 из `GATES_TA.md` с EVIDENCE), кодер, 14.11.2026 09:25 по `date`

Код: `models_v2/s18/ta_core.py` (рекурсия, выбор α и b, ā, входы), `ta_core_chk.py` (C.G1, C.G4, оболочка), `ta_core_known.py` (C.G3), `ta_core_pit.py` (C.G2). Тесты — тестировщик (`tests/test_s18_ta_core*.py`).
Каждый запуск `--check*` печатает «sha256 входов, выходов TA/, CHECKPOINT и реестра до и после равны (8 файлов)»; код возврата 0.

## C.G1 — вложение
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-nest
EXPECT: TA1 и TA(a := 1) на реальной RV = rck.pi, X1_R, F и de_e1_state.run (π, α) побитно; TAC(ā := 1), TAX(b := 0) = TA1, TAP(a^P := a) = TA на синтетике; мутант без ветки a = 1 ≠; sha до/после равны; код 0
EVIDENCE: 09:24 rc = 0; «--check-nest: ok»; n = 2198; мутант TA-M4: maxΔπ = 9,44e-16 (≠ побитно, пойман); S-TA, S-TAC, S-TAX, S-TAP с реальной активностью на реальной RV не вызываются

## C.G2 — PIT боевым путём
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-pit
EXPECT: 106 месяцев × 5 видов через `ta_core.series`: порча будущего (Y ×7, a и a_shift ×3, ln a ×3) не меняет π, X1, F, α, α_eff, ā, b на днях ≤ D; мутанты TA-M1, M2, M3, M5, M11, M12 дают отличие; код 0
EVIDENCE: 09:24 rc = 0; «--check-pit: ok»; 106 месяцев; пойманы: TA-M1, M2 (a и ln a), M3, M5 (np.roll и +252), M11, M12; S-TA1 = de_e1_state.run на синтетике; порча действует на будущее (проверка не слепа); 34 с

## C.G3 — известный ответ
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-known
EXPECT: 4 пары ≤ 1e-15; series = ta_run_ref (TA, TAC, TAP) и recurse = ta_pass_ref при α ∈ сетке побитно; a ≡ 1 = de_e1_state.run; код 0
EVIDENCE: 09:24 rc = 0; «--check-known: ok»; ручной якорь дня 1: π = 0,2914696327864206; ā = определению (независимый поиск окна)

## C.G4 — входы заморожены, часы по видам
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-inputs
EXPECT: C, β, refit_date = rck; M, s = x1; a, ash, q = act, 0 пропусков; источники часов по видам; AST без fit_month, fit_r, walk, beta_gap, np.roll; sha act d1fb6ada943a7137; код 0
EVIDENCE: 09:24 rc = 0; «--check-inputs: ok»; мутанты TA-M16 (TA←ash, TAP←a, TAC←a, TA1←a) и AST (6 вариантов) пойманы

## C.G5 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_core*.py -q
EXPECT: все прошли; мутанты в копии — на тестировщике
EVIDENCE: 09:24 «106 passed in 102.15s» (тесты написал тестировщик; мутанты в копии кодер не запускал). Один из ранних прогонов дал падение `test_check_passes_and_changes_no_file_ta_m10[--check-pit]` — снимок каталогов `docs/otchety/harj_struct` менялся параллельной записью других агентов; повтор отдельно — прошёл

## Реестр
закрыто 5 из 5 (C.G5 — по тестам тестировщика); ABANDON: 0; pending: 0
