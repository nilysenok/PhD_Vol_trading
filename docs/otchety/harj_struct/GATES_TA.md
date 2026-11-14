# GATES_TA — гейты листов реализации пилота TA (`S_TA_SPEC.md` разд. 10), объявлены архитектором 14.11.2026 до счёта

Закрывают исполнители листов: кодер — гейты своего листа; тестировщик — свои тесты с мутациями TA-M1…TA-M18 (`S_TA_SPEC.md` разд. 10), мутанты — в копии. Дирижёр перезапускает CHECK перед слиянием (`polnota.md` п. 14). EVIDENCE до запуска — `pending`.
Все CHECK только читают, кроме явно названных команд записи: TA-SYN `--write`, TA-REG `--register`, TA-RUN `--run`, TA-EVAL `--write`, TA-DOC `--write`. Каждый `--check*` печатает sha256 своих выходов до и после; различие — FAIL (TA-M10).
Боевой путь (№ 182 в): проверки рекурсии вызывают `ta_core.series`, проверки допуска — `ta_syn.run`, а не внутренние функции. Проверка отчёта сверяет вердикты с Δ, p и TA-DEC (№ 182 б).
Реальная RV читается только в C.G1 (вложение S-TA1 = S-RCK: это вход самой рекурсии S-RCK) и в TA-RUN после регистрации. C.G2 и весь TA-SYN — на синтетике.

## Лист TA-CORE

## C.G1 — вложение: код TA при a ≡ 1 = S-RCK побитно; вложения S-TAC, S-TAP, S-TAX; мутация TA-M4 ловится
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-nest
EXPECT: `series("TA1", rv)` и `series("TA", rv)` с a := 1: π = `rck.pi`, X1 = `rck.X1_R`, F = `rck.F` побитно (`np.array_equal`); α по дням = `de_e1_state.run` побитно; S-TAC при ā := 1 и S-TAX при b := 0 — то же побитно; S-TAP при a^P := a = S-TA побитно (на синтетике, разд. C.G2); мутант «1 − (1 − α)^a без ветки» даёт ≠; S-TA, S-TAC, S-TAX, S-TAP на реальной RV **не вызываются**; sha `rck.parquet` и выходов до и после равны; код 0
EVIDENCE: pending

## C.G2 — PIT боевым путём: порча будущего не меняет прошлое у всех пяти видов; мутации TA-M1, M2, M3, M5, M11, M12, M14 ловятся
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-pit
EXPECT: синтетика Y = F_S-RCK·Z (Z = `iv_syn.noise`, SeedSequence([20261114, 269, 777])); для каждого первого торгового дня месяца D (106): Y пар с t⁺ > D ×7 и активность сессий > D ×3 (a_clock, a_shift, ln a) — π, α, ā, b, F всех видов на днях ≤ D побитно те же (через `ta_core.series`); мутанты «пара j входит в день j», «a сессии после t⁺», «a / среднее по D_M», «ā по всем парам», «b по всем парам», `np.roll` в a^P дают отличие; код 0
EVIDENCE: pending

## C.G3 — известный ответ рекурсии; эталон `ta_spec_chk.ta_pass_ref`
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-known
EXPECT: пример из 4 пар (ручной расчёт: lg, α_eff, π по шагам, до 1e-15) совпадает; `series` на синтетике (200 дней) = `ta_spec_chk.ta_pass_ref` побитно для видов TA, TAC, TAP при фиксированном α; при a ≡ 1 = `de_e1_state.run` побитно; код 0
EVIDENCE: pending

## C.G4 — входы заморожены, каждый вид — со своими часами; мутации TA-M5, M6, M16 ловятся
CHECK: python3 -W ignore -m models_v2.s18.ta_core --check-inputs
EXPECT: C, β, refit_date побитно = `rck.parquet`; M, s побитно = x1; a = `act.a_clock` на t⁺, ash = `act.a_shift` на t⁺, q = ln `act.a_clock` на d — побитно, 0 пропусков; источник часов по видам: TA ← a_clock, TAP ← a_shift, TAC ← ā из a_clock, TA1 ← 1 (мутант с чужим источником ловится); AST `ta_core.py`: нет вызовов `fit_month`, `fit_r`, `walk`, `beta_gap`, `np.roll`; sha `act.parquet` d1fb6ada943a7137; код 0
EVIDENCE: pending

## C.G5 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_core*.py -q
EXPECT: все прошли; мутанты TA-M1…M6, M11, M12, M14, M16 — в копии, каждый роняет хотя бы один тест
EVIDENCE: pending

## Лист TA-SYN

## Y.G1 — допуск посчитан и записан; проверка пересчитывает и только читает
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check
EXPECT: пересчёт по сидам SeedSequence([20261114, 269, r]), r = 0…199, побитно = `S_TA_SYN.csv` и ключу `S.TA.SYN`; `admitted` выведен из частей (а), (б), (в) кодом; sha выходов до и после равны; код 0
EVIDENCE: pending

## Y.G2 — правила допуска не тронуты: k по разрыву, R = 200, пороги; мутации TA-M14, M18 ловятся
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check-rules
EXPECT: k — наименьшее из {1; 2; 3; 4} с mean g_C ≥ 0,5 % Q_or, иначе 4 и `k_bound = True` (по пробе ожидается 4, True) — посчитан до вызова процедуры; R = 200; пороги 0,15 и −0,15 % — литералы спецификации; мутанты «k по выходу процедуры», «R = 100», «порог 0,13», «проверка мимо `ta_syn.run`» ловятся; код 0
EVIDENCE: pending

## Y.G3 — синтетика не читает реальную RV; мутация TA-M8 ловится
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check-iso
EXPECT: AST и перехват `pd.read_parquet`: колонки `rv` не читаются ни из одного файла; Y — единственный вход потерь рекурсии; мутант «Y := реальная RV» ловится; код 0
EVIDENCE: pending

## Y.G4 — истина в классе и мера верна; мутация TA-M17 ловится
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check-truth
EXPECT: «нулевой»: g_1 = 0 точно; S-TA1 с фиксированным α* на Y «нулевого» = F* побитно, S-TA с фиксированным α* на Y «скорости» = F* побитно (e = 0); e(F) ≥ 0 у всех рядов; Z = `iv_syn.noise`; мутанты «g с выбранным α», «e со знаком минус» ловятся; код 0
EVIDENCE: pending

## Y.G5 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_syn*.py -q
EXPECT: все прошли; мутанты TA-M8, M14, M17, M18 — в копии, каждый роняет хотя бы один тест
EVIDENCE: pending

## Лист TA-REG/RUN

## R.G1 — регистрация до прогноза; отказы до первой записи; мутация TA-M13 ловится
CHECK: python3 -W ignore -m models_v2.s18.ta_reg --check
EXPECT: в `ALL_TRIALS.csv` 4 строки S-TA, S-TAC, S-TAX, S-TAP с одной меткой `registered_at`, статус по `S.TA.SYN`; ключ `S.TA.registered`: n = 877, n_wide = 3459 при допуске (иначе n = n_base); метка регистрации раньше mtime любого `TA/*.parquet`; отказ при отсутствии `S.TA.SYN`, существующих выходах, id или ключе — до записи (проверка в копии реестра); проверка по id, не по позиции строки; код 0
EVIDENCE: pending

## R.G2 — прогон: первым S-TA1 = S-RCK побитно; S-RCK не тронут; мутация TA-M7 ловится
CHECK: python3 -W ignore -m models_v2.s18.ta_run --check
EXPECT: S-TA1 (код TA, a ≡ 1) = `rck.pi`, `rck.X1_R`, `rck.F` побитно; sha `rck.parquet` 97d6fff21834f09e до и после; 4 выхода `TA/{ta,tac,tax,tap}.parquet` = пересчёту побитно; d, t_plus, rv выходов = `rck.parquet`; существующий выход с иным содержимым — отказ; код 0
EVIDENCE: pending

## R.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_reg*.py tests/test_s18_ta_run*.py -q
EXPECT: все прошли; мутанты TA-M7, M13 — в копии
EVIDENCE: pending

## Лист TA-EVAL

## E.G1 — таблицы оценки; Холм с N своего ключа; ключ до таблиц с p; мутации TA-M9, M10 ловятся
CHECK: python3 -W ignore -m models_v2.s18.ta_eval --check
EXPECT: таблицы `S_TA_*.csv` = пересчёту; N Холма = `S.TA.registered.n` (877 при допуске), m = 10, мутанты «N = строки», «максимум по `S.*.registered`» ловятся; ключ `S.TA.eval` записан раньше таблиц с p; Σ вкладов лет = Δ (≤ 1e-12); sha выходов до и после равны; код 0
EVIDENCE: pending

## E.G2 — решение TA-DEC и DX-LVL выведены кодом из таблиц
CHECK: python3 -W ignore -m models_v2.s18.ta_eval --check-dec
EXPECT: TA-DEC пересчитан из H-TA1…H-TA4, LVL, наборов А и Б по таблице = записанному; F_lvl собран по разд. 6.1 (π сдвинут на среднее логит-разности месяца, β заморожен); подмена Δ или p в копии таблицы меняет вывод; код 0
EVIDENCE: pending

## E.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_eval*.py -q
EXPECT: все прошли; мутант TA-M9 — в копии
EVIDENCE: pending

## Лист TA-DOC

## O.G1 — отчёт из таблиц; вердикты сверены с Δ, p и TA-DEC; мутация TA-M15 ловится
CHECK: python3 -W ignore -m models_v2.s18.ta_doc --check
EXPECT: `S_TA_REPORT.md` = генератору побитно; первая строка — по разд. 6.5; строка ответа «да / нет» согласована с TA-DEC (да ⇔ TA-DEC-1); каждое «лучше» — при Δ < 0, каждое «подтверждено» — при p Холма < 0,05 и p SPA < 0,05; мутанты «да при TA-DEC-3», «подтверждено при p 0,2», «подменённое число» ловятся при согласованно подменённом sha в ключе; код 0
EVIDENCE: pending

## O.G2 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_doc*.py -q
EXPECT: все прошли; мутант TA-M15 — в копии
EVIDENCE: pending

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 0 из 18; ABANDON: 0; pending: 18
