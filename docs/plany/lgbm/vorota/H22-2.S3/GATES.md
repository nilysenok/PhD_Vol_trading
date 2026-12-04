# GATES — В4-H22F, кандидат H22-2.S3, kodir, 04.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `P=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`.

## G1 — `--dev-equal`: max |Δ ln F| = 0, отметка записана
CHECK: `python3 -m models_v2.gl3v.lgbm_h22f --dev-equal --data-root $P`
EXPECT: rc 0; S1, S2, S3 по 21097 строк, «max |Δ ln F| = 0.0, побитно: да»; файл `data/regen/gl3v_lgbm/h22f/DEV_EQUAL_OK.json` с sha кода
EVIDENCE: «S1/S2/S3: строк 21097, max |Δ ln F| = 0.0, побитно: да; dev-equal: max |Δ ln F| = 0.0; sha кода 8a8f447b…76e7; отметка записана» (прогон 04.12 12:13 и повтор в конце листа)

## G2 — тесты зелёные, мутанты пойманы
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_h22f*.py -q -s | grep -E "MUTANT-CAUGHT|passed"`
EXPECT: все passed; восемь строк MUTANT-CAUGHT (замок после чтения, чтение без фильтра, слой видит будущее, якорь d+1, «<» вместо «≤», t⁺ < d, H = 21, ничья → большее)
EVIDENCE: «40 passed in 9.40s», 8 строк MUTANT-CAUGHT (вывод выше в отчёте)

## G3 — `--gate` без строки в VOROTA.csv: отказ до чтения, ни замка, ни ряда, ни результата
CHECK: `python3 -m models_v2.gl3v.lgbm_h22f --gate --data-root $P; echo rc=$?; ls data/regen/gl3v_lgbm/h22f docs/plany/lgbm/vorota/H22-2.S3`
EXPECT: «отказ --gate (данные не читались, ничего не записано)», rc 3; в каталоге данных только DEV_EQUAL_OK.json
EVIDENCE: «отказ --gate (данные не читались, ничего не записано): - нет строки H22-2.S3 в VOROTA.csv», rc=3; `ls`: только DEV_EQUAL_OK.json. Тесты `test_gate_refusals_before_any_read[…7 причин]` — зелёные

## G4 — sha замыкания напечатан `--sha` и стабилен
CHECK: `python3 -m models_v2.gl3v.lgbm_h22f --sha` (дважды)
EXPECT: одинаковые 64 hex; равен sha в отметке dev-equal
EVIDENCE: `8a8f447bd9e95fc8565a6eff765b25d8250f9b8083624b6afd7b1f38ea6a76e7` дважды; в DEV_EQUAL_OK.json то же

## G5 — DOPOLNENIE.md: у каждого звена файл:строка
CHECK: РУЧНОЙ — просмотр таблиц `docs/plany/lgbm/vorota/H22-2.S3/DOPOLNENIE.md` против `models_v2/gl3v/lgbm_h22a/*.py` (номера строк сверены по `cat -n`)
EXPECT: каждая строка таблицы содержит файл:строка и тест
EVIDENCE: сверено по всем строкам таблиц; расхождений нет

## G6 — реальные данные после 30.12.2021 не читались
CHECK: РУЧНОЙ — журнал команд листа: на реальных данных выполнялись только `--dev-equal` (предикат даты ≤ 31.12.2021, ряд F3 dev, t⁺ ≤ 2021-12-30), `--sha`, `--check`, `--gate` без строки (отказ до чтения); у файла full прочитаны только схема и число строк из метаданных parquet (без значений)
EXPECT: нет чтения строк ≥ 2022
EVIDENCE: подтверждено; число строк full (39577) попало на экран из метаданных — раскрыто в отчёте

## G7 — `--check` ничего не пишет; неизвестный флаг — отказ без записи
CHECK: тесты `test_gate_end_to_end_known_answer_files_and_check_reads_only`, `test_check_mutant_that_writes_is_caught_by_tree_snapshot`, `test_cli_unknown_flag_refused_without_any_write`
EXPECT: снимок каталога до/после совпал; мутант, пишущий в `--check`, ловится
EVIDENCE: passed (в составе G2)

## G8 — замечания З2, З3, З4 закрыты тестами и документом
CHECK: `pytest tests/test_gl3v_lgbm_h22f_h22a.py -q`
EXPECT: З2 (`test_z2_*`, мутант t⁺ < d), З3 (`test_z3_*`, мутант 21), З4 (`test_z4_*`, ничьи, minobs, RV = 0 / NaN), остановка и выходные (`test_halt_and_weekend_…`), < 12 бумаг — passed
EVIDENCE: 11 passed

## G9 — ворота: известный ответ на границе, порядок «замок → чтение», фильтр даты
CHECK: тесты `test_goal_boundary_*`, `test_lock_written_before_any_read_…`, `test_predicate_excludes_forbidden_rows_…`, `test_gate_end_to_end_…`
EXPECT: ровно цель — «пройдены»; на ulp выше — «не пройдены»; замок существует при каждом чтении; строка 2026-03-02 не читается
EVIDENCE: passed (в составе G2)

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
