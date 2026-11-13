# GATES_AM_DATA — лист AM-DATA, EVIDENCE (кодер, 13.11.2026)

Входы сверены: `S_AM_SPEC.md` sha256[:16] c6729c883fb53f41 (= в задании); sha входов calendar 6fc6fb60b8625f85, SBER архив b451cb48473ac15c, новые d44469b4897a25c5 — совпали (печатаются в `--check`).

## D.G1
CHECK: python3 -W ignore -m models_v2.s18.am_data --check
EXPECT: см. GATES_AM.md D.G1
EVIDENCE: rc 0. «сессий 3124; U1 min 0.99928 max 1.00118 (0 дней вне); v>0 True; r0 2016-06-03; a: 2874 сессий, среднее 0.995052028, обрезано снизу 65 сверху 18; U2 дней 17; sha256 выхода до/после d1fb6ada943a7137 / d1fb6ada943a7137; ОК». AST: нет `build_daily`, строк "rv", "C_sessions.parquet". Среднее сверено с аудитом до 3 знаков (аудит даёт 0,995; точнее проверить нечем).

## D.G2
CHECK: python3 -W ignore -m models_v2.s18.am_data --check-pit
EXPECT: см. GATES_AM.md D.G2
EVIDENCE: rc 0. 5 d (seed 0): 2019-03-25, 2019-08-14, 2021-09-21, 2023-02-09, 2025-04-18 — v, N, a_raw, a, a_clock, a_shift, q22 побитно те же; обрезка по cut = префикс. Мутанты пойманы: AM-M1 (a, a_clock, a_raw, q22), AM-M2 (N, a, …), AM-M11 (q22), сдвиг −252 (a_shift).

## D.G3
CHECK: python3 -W ignore -m models_v2.s18.am_data --check-shift
EXPECT: см. GATES_AM.md D.G3
EVIDENCE: rc 0. a_shift = a_{r−252} побитно с r0 = 2016-06-03 (2622 сессии), = 1 до r0, мультимножества равны. Мутанты пойманы: np.roll («a_shift ≠ 1 до r0»), сдвиг −252 (все три проверки).

## D.G4 (тесты тестировщика)
CHECK: python3 -m pytest tests/test_s18_am_data*.py -q
EVIDENCE: `test_s18_am_data.py` — 15 passed. Общий прогон на момент записи: 11 failed (файлы тестировщика в работе). Первый разобранный отказ — `test_s18_am_data_pit.py` меняет только `value` (без `volume`) → срабатывает стоп U1 (R2, по спецификации), SystemExit. Код не менялся; передано тестировщику.
