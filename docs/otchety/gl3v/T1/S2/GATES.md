# GATES — Р5-SIMPHJ: глубокое упрощение HAR-J h1, h5 (kodir, автор T1, 28.11.2026)

## G1 — карточка S2_CARD.md до счёта; регистрация каждого кандидата до его расчёта; N ≤ 90
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s2_reg.py tests/test_gl3v_t1s2_rule.py
EXPECT: зелёные; ни одна проверка не пропущена после счёта
EVIDENCE: reg 3 passed, rule 15 passed (28.11 21:0x); регистраций листа 45 ≤ 90 (awk по REESTR.csv: 45 reg, 39 res). ↺ см. NARUSHENIE.md: 12 пар h5 записаны тестом (не доступно гейту «только дописано тестом» до исправления; исправлено заглушкой `no_real_registry_writes`)

## G2 — вложение: кандидат с выключенным упрощением ≡ исходная версия побитно; реальная S1 dev воспроизводится
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s2_calc.py
EXPECT: зелёные
EVIDENCE: 14 passed (в том числе `test_nesting_k1_without_l_equals_t1s_bitwise` ×6 при h = 1, 5, 22 и het pool/fe, `test_nesting_real_s1_dev_series_equals_saved_file`)

## G3 — PIT: переобучение реже, уровень L, калибровка на своём ряде (37); мутанты ловятся
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s2_pit.py
EXPECT: зелёные
EVIDENCE: 11 passed (мутанты: модель шага из будущего, L по всей выборке, КЛ с чужого ряда — ловятся)

## G4 — правило (42) через `stat.ni_upper` против точной; цепочки до первого не прошедшего; сочетание и откат; рекомендация
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s2_rule.py tests/test_gl3v_t1s2_tables.py
EXPECT: зелёные (в том числе воспроизведение закрытого решения S1 h1: 0,27 % / 0,87 %)
EVIDENCE: rule 15 passed, tables 4 passed (`test_step_row_reproduces_closed_decision_of_t1s_for_s1`: потеря и граница совпали с `T1/S/decision.json` до 1e-9)

## G5 — dev: цепочки h1 (C, R, F) и h5 (P, C, R, F), сочетание, decision.json
CHECK: zapusk T1S2-dev2 `s2_run --dev`
EXPECT: s2_dev_variants.csv, decision.json, inputs.json, строки res в реестре
EVIDENCE: ok (ZAPUSKI.csv, T1S2-dev2 rc 0; первый прогон T1S2-dev — fail, см. NARUSHENIE.md); h1: рекомендована R1, h5: остаётся K6x0 + КЛ1

## G6 — full принятых кандидатов
CHECK: zapusk T1S2-full `s2_run --full`
EXPECT: s2_full_*.csv; регистрация до расчёта
EVIDENCE: ok; h1 R1 + КЛ1: М17 full 0,3744 (цель 0,480); h5 принятых нет — full не считался

## G7 — время обучения и прогноза (1 поток; одна бумага и панель)
CHECK: zapusk T1S2-time `s2_run --time`
EXPECT: timing.json
EVIDENCE: ok; timing.json (exact, current и все кандидаты)

## G8 — отчёты S2_DEV.md, S2_FULL.md, S2_SLOZHNOST.csv, SPEC_REKOM.md генератором; `--check` не пишет
CHECK: python3 -W ignore -m models_v2.gl3v.t1s2.s2_report --check; pytest tests/test_gl3v_t1s2_report.py
EXPECT: OK; подмена числа ловится; неизвестный флаг — отказ
EVIDENCE: «OK: отчёты совпадают с пересчётом»; report 8 passed; `s2_run --help` rc 2 без записи

## G9 — компактная спецификация рекомендованной версии по h (формула, число параметров, ссылки файл:строка)
CHECK: pytest tests/test_gl3v_t1s2_report.py::test_spec_refs_point_to_definitions_in_code; ручной просмотр SPEC_REKOM.md
EXPECT: тест зелёный
EVIDENCE: passed; SPEC_REKOM.md — h1 R1 (5 параметров), h5 K6x0 + КЛ1 (21)

## G10 — тесты не пишут в боевой реестр и в закрытые каталоги
CHECK: git diff --stat docs/otchety/gl3v/FIX docs/otchety/gl3v/T1/S models_v2/gl3v/t1s models_v2/gl3v/t1; тесты листа 55 passed
EXPECT: пусто
EVIDENCE: diff пуст; автоматическая заглушка записи в реестр в тестах правил; единственное нарушение — NARUSHENIE.md (исправлено, раскрыто)
