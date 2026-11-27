# GATES — T3, цикл 2, dev (kodir, автор T3), 26.11.2026; закрыто 27.11.2026 (продолжение после обрыва)

Команды из корня репозитория; `OMP_NUM_THREADS=1`.

## G1 — карточка, литература, гейты лежат до кода; sha карточки в реестре раньше любого результата T3c2
CHECK: python3 -m models_v2.gl3v.t3.c2check card
EXPECT: «card: OK»
EVIDENCE: «card: OK», rc 0 (27.11 03:3x)

## G2 — тесты цикла 1 зелёные
CHECK: python3 -m pytest -q -p no:warnings tests/test_gl3v_t3_*.py
EXPECT: «99 passed»
EVIDENCE: «99 passed in 6.82s»; весь `tests/test_gl3v_*.py` — 503 passed

## G3 — mix: rv и цели совпадают с диссертацией, 23 + 211 признаков, HAR-J-имён нет
CHECK: python3 -m models_v2.gl3v.t3.c2check mix
EXPECT: «mix: OK»
EVIDENCE: «mix: OK», rc 0

## G4 — цель Y1: известный ответ f = exp(ŷ)·rv_m; нефинитный rv_m только 2014 и только в fit
CHECK: python3 -m models_v2.gl3v.t3.c2check target
EXPECT: «target: OK»
EVIDENCE: «target: OK», rc 0

## G5 — dart-past: PIT-выбор n, Y = 2017 → n_json, tie → меньшее n, fit без t⁺ > 31.12.(Y−1)
CHECK: python3 -m models_v2.gl3v.t3.c2check dart
EXPECT: «dart: OK»
EVIDENCE: «dart: OK», rc 0

## G6 — замер одного dart-обучения h = 22 (n_json) и пересчёт бюджета
CHECK: python3 -m models_v2.gl3v.t3.c2dart bench 22
EXPECT: печать cpu_s и оценки процессо-ч B1 ≤ потолка
EVIDENCE: {"h": 22, "n_fit": 27717, "cpu_s": {"368": 33.9, "1471": 191.5}, "est_B1_process_h": 1.67}; потолок 16 (ADD1) — выполнено. Факт: ≈ 1,86 процессо-ч по json рядов (B1 1,45)

## G7 — каждый T3c2 `res` имеет более ранний `reg`; reg без res — 0; ряды цикла 1 не изменены
CHECK: python3 -m models_v2.gl3v.t3.c2check registry
EXPECT: «registry: OK; orphans 0; c1 files unchanged»
EVIDENCE: «registry: OK; orphans 0 []; c1 files unchanged (931)»; decisions_h*.jsonl (26 строк) против `qlike_dev` реестра — 0 расхождений (скрипт сверки в scratchpad)

## G8 — h = 22: таблица D1 по ступеням
CHECK: python3 -m models_v2.gl3v.t3.c2stage 22 table
EXPECT: строки совпадают с decisions_h22.jsonl и реестром
EVIDENCE: 8 строк ступеней (M1, Y1, RG1–4, B1, AV): M1 accept; остальные reject, AV accept (R1); числа — C2_DEV.md, разд. h = 22; сверка с реестром — G7

## G9 — то же для h = 5
CHECK: python3 -m models_v2.gl3v.t3.c2stage 5 table
EXPECT: как G8
EVIDENCE: 9 строк (M1, Y1, RG1–4, B1, B2, AV): принята M1, RG3; остальные reject; AV accept

## G10 — то же для h = 1
CHECK: python3 -m models_v2.gl3v.t3.c2stage 1 table
EXPECT: как G8
EVIDENCE: 9 строк: принята M1, RG4; Y1, B1, B2 reject; AV accept

## G11 — F2: R6 (плато, размах троек, к1, к2) по каждому h
CHECK: python3 -m models_v2.gl3v.t3.c2final <h> table  (h = 22, 5, 1)
EXPECT: файлы F2_h<h>_table.json; R6 по пунктам
EVIDENCE: три файла F2_h22/5/1_table.json есть; R6 по пунктам — C2_DEV.md; R6 не пройдена ни на одном h (h = 1 — только по плато +1,05 %). Команда `c2final <h> table` — диспетчер, добавленный после регистраций (↺ 2 в C2_DEV.md)

## G12 — отчёт C2_DEV.md: числа перемерены из рядов и реестра
CHECK: python3 -m models_v2.gl3v.t3.c2check report
EXPECT: «report: OK»
EVIDENCE: «report: OK», rc 0 (c2report пересобирает файл из рядов, реестра и F2-таблиц; `--check` не пишет)

## G13 — full_report.py --check: пересборка C1_FULL.md без записи совпадает с файлом
CHECK: python3 -m models_v2.gl3v.t3.full_report --check
EXPECT: rc 0, «check: OK»; sha файлов до/после равны
EVIDENCE: «check: OK», rc 0; sha256 C1_FULL.md до и после — e294505936a7aabd3ed23335b8511dc98e200706 (shasum)

## G14 — dev-граница: ни одной строки ≥ 2022; scope-guard L0
CHECK: python3 -m models_v2.gl3v.common.check --scope-guard
EXPECT: «ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ»
EVIDENCE: «ИТОГ: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ»

## T3-F3 — расхождение `c2report --check` (27.11)
Причина: C2_DEV.md записан 03:27:52, таблицы F2_h*_table.json пересобраны 03:27:55–59 уже с рядом DB для h = 5 и 1 (ряды DB — 03:19–21); отчёт не получил строк DB (4 строки в h = 5 и h = 1). Существующие числа и ряды не менялись, добавлены только строки DB.
CHECK: python3 -W ignore -m models_v2.gl3v.t3.c2report --check; python3 -W ignore -m pytest tests/test_gl3v_t3_c2_report_sync.py -q
EXPECT: «report: OK», rc 0; тест-воспроизведение XPASS (strict) после пересборки отчёта `--write`
EVIDENCE: «report: OK»; test_report_equals_rebuild_from_tables — XPASS(strict), после чего xfail-метку снимает тестировщик

## ABANDON (только с причиной; не удалять)
(нет)

## Реестр
закрыто 14 из 14; ABANDON: 0; pending: 0. Не сделано (вне гейтов): R9 — режимы и шкалы Ц/С (см. C2_DEV.md, ↺ 4).
