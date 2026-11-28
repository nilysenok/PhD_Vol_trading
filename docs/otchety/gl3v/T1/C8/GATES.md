# GATES — Р5-HJ22: HAR-J h = 22, цикл 8 (kodir, автор T1, 28.11.2026)

Закрыто 10 из 10 (G8: full не считался — принятых нет; отказ проверен). Ручных гейтов нет.

## G1 — ANALIZ.md: причины непрохождения КЛ1 по (24) на dev и выигрыша 19 % на full; таблица из сохранённых рядов генератором
CHECK: python3 -W ignore -m models_v2.gl3v.t1c8.c8_analiz --write ; ... --check ; pytest tests/test_gl3v_t1c8_report.py
EXPECT: OK, зелёные; числа ANALIZ.md совпадают с `analiz_*.csv`
EVIDENCE: `--check` → OK; тест `test_analiz_dev_numbers_equal_closed_kal_table` (КЛ1 dev = `KAL_DEV.csv`, 1e-6) и `…_oracle_is_a_lower_bound` зелёные; числа ANALIZ.md сверены с `analiz_years.csv`, `analiz_cuts.csv` (КЛ1 dev 0,5001 / КЛ0 0,5363; full 0,7419 / 0,9137; без 2022 −10,7 %; оракул dev −16,9 %, без 2020 −3,6 %)

## G2 — карточка до счёта; регистрация пар dev строго до расчёта и до рядов
CHECK: c8_run --reg ; tests/test_gl3v_t1c8_run.py
EXPECT: пары `T1-C8-*` в реестре раньше файлов `T1c8.*`; код и карточка в реестре = текущие
EVIDENCE: `--reg` → «зарегистрировано новых пар: 13» (18:1x, до запуска расчёта 18:13:35); код sha 48330335dab4, карточка sha 3868fcb6eb96 совпадают с реестром; `test_real_registry_has_registration_before_series_files`, `test_registration_precedes_series_files` зелёные

## G3 — воспроизведение: B0 на dev побитно (1e-12) равен `T1-FULL-FINAL` h22
CHECK: pytest tests/test_gl3v_t1c8_calc.py
EXPECT: зелёные
EVIDENCE: `test_b0_dev_series_equals_saved_final_h22` зелёный (21 097 строк, rtol 1e-12)

## G4 — известные ответы: σ̂² по закрытым парам, регрессоры 66/126/режим, мир с долгой памятью
CHECK: pytest tests/test_gl3v_t1c8_level.py tests/test_gl3v_t1c8_calc.py
EXPECT: зелёные
EVIDENCE: 12 passed (known answer A1/A2: ddof = 1, окно, порог 60; A1 при неограниченном окне ≡ КЛ1 побитно; q66/s126/rmax126; мир: b_q66 = 0,3 восстановлен, без столбца — нет)

## G5 — PIT и мутанты
CHECK: pytest tests/test_gl3v_t1c8_pit.py tests/test_gl3v_t1c8_level.py
EXPECT: зелёные
EVIDENCE: зелёные: «закрыто + 1», расширяющееся окно, окно регрессора до d + 1, обучение с годом теста — ловятся; 5 параметризаций «шаги ≤ 2018 не видят данных с 2019»

## G6 — контроли CL, CU, правило принятия
CHECK: pytest tests/test_gl3v_t1c8_ctrl.py
EXPECT: зелёные
EVIDENCE: 8 passed (сдвиг только добавленных столбцов / множителя, 20 лагов, p = (1 + k)/21, условия (1)–(4), абляция G1 против V2)

## G7 — dev: 6 вариантов + контроли, decision.json
CHECK: zapusk C8-dev: c8_run --dev
EXPECT: dev_*.csv, decision.json
EVIDENCE: `ZAPUSKI.csv` C8-dev ok rc 0 (11 с); decision: выбран нет, принятых нет; результаты 13 пар дописаны в реестр (`res`)

## G8 — full только принятым; без принятых — отказ до регистрации
CHECK: c8_run --full ; tests/test_gl3v_t1c8_run.py
EXPECT: отказ rc 1 без строк реестра
EVIDENCE: «full не считается: ни один вариант не принят на dev», rc 1; строк реестра 2602 до и после; `test_full_refused_without_accepted_writes_nothing`, `test_full_registers_each_accepted_before_computing` зелёные

## G9 — отчёты генератором, `--check` ничего не пишет
CHECK: c8_report --write ; c8_report --check ; tests/test_gl3v_t1c8_report.py
EXPECT: OK
EVIDENCE: `--check` → OK (C8_DEV.md); `test_check_reads_only_and_catches_substituted_number` зелёный (подмена числа ловится в C8_DEV.md и C8_FULL.md)

## G10 — узкая проверка
CHECK: py_compile models_v2/gl3v/t1c8/*.py ; pytest tests/test_gl3v_t1c8_*.py tests/test_gl3v_t1c7_*.py -q ; c7_report --check ; kal.report --check
EXPECT: зелёные
EVIDENCE: 68 passed; `c7_report --check` OK; `kal.report --check` OK
