# GATES — лист Р5-DX (диагностический цикл гибрида, Ж-315 п. 7.2, толкование (71))

Владение: `models_v2/gl3v/dx5/*`, `docs/otchety/gl3v/T4/DX5/*`, `tests/test_gl3v_dx5_*.py`. Оракулы — только потолок запаса; в реестр испытаний не регистрируются, в прогнозы и выбор не попадают.
Окна: dev (строго t⁺ ≤ 31.12.2021, выбор и решения), full (М17 2017–2025, справочно, «просмотр, не для выбора»; цели 0,300 / 0,600 / 0,700 заданы на full).

G1. Вход: версии «наиболее точные» по FIX, ряды сверяются по sha со снимком `DX5_INPUTS.json`.
- CHECK: `python3 -m models_v2.gl3v.dx5.gen --check`
- EXPECT: rc 0, «входы совпали со снимком»
- EVIDENCE: rc 0; «входы совпали со снимком» (28.11, после финальной пересборки)

G2. Оракулы (а)–(д) по h = 1, 5, 22 на dev и full; известный ответ на синтетике.
- CHECK: `python3 -m pytest tests/test_gl3v_dx5_oracle.py -q`
- EXPECT: все passed
- EVIDENCE: `tests/test_gl3v_dx5_*.py`: 30 passed (oracle 9, pit 8, gen 13)

G3. Пороги режимов и смещение — только прошлое (PIT); мутанты «пороги по всей выборке», «будущее окно в смещении» ловятся.
- CHECK: `python3 -m pytest tests/test_gl3v_dx5_pit.py -q`
- EXPECT: все passed
- EVIDENCE: passed (входят `test_mutation_thresholds_on_whole_sample_are_caught`, `test_pit_c_ignores_future_and_mutation_is_caught`, `test_level_vs_dyn_ignores_future_rows_and_mutation_is_caught`)

G4. Оракул не попадает в прогноз и в реестр: сканер импортов; неизвестный флаг генератора — отказ.
- CHECK: `python3 -m pytest tests/test_gl3v_dx5_gen.py -q`
- EXPECT: все passed
- EVIDENCE: passed (`test_unknown_flag_and_no_flag_refuse_without_writing`, `test_oracle_modules_import_no_registry_or_forecast_code`, `test_nobody_imports_dx5_oracle_into_forecasts`, `test_scanner_catches_forbidden_import_mutation`)

G5. Отчёты `DX5_h{1,5,22}.md` и CSV пересобираются побитно из снимка (`--check` не пишет).
- CHECK: `python3 -m models_v2.gl3v.dx5.gen --check`
- EXPECT: rc 0, «выходы совпали»
- EVIDENCE: rc 0; «выходы совпали»; `test_check_reads_only_and_is_green`, `test_check_catches_substituted_number_in_report` passed

G6. Диагностики: эконометрика против ML (годы, бумаги, режимы), общие плохие дни, уровень против динамики, корреляции ошибок, неиспользуемые признаки — по каждому h в отчёте.
- CHECK: `python3 -m models_v2.gl3v.dx5.gen --check-sections`
- EXPECT: rc 0, все разделы есть в трёх отчётах
- EVIDENCE: rc 0; «все разделы есть в трёх отчётах»

G7. Главный вывод по h («может / не может дать цель в идеале») выведен из таблицы оракулов кодом, не вписан текстом.
- CHECK: `python3 -m pytest tests/test_gl3v_dx5_gen.py -q -k verdict`
- EXPECT: passed
- EVIDENCE: 3 passed (`test_verdict_derived_from_table_three_cases`, `…mutation_level_row_counted_as_weights_is_caught`, `…text_uses_target_not_typed_number`)

G8. Файлы ≤ 200 строк, функции ≤ 40; `python3 -m py_compile` своих файлов.
- CHECK: `python3 -m py_compile models_v2/gl3v/dx5/*.py tests/test_gl3v_dx5_*.py`
- EXPECT: rc 0
- EVIDENCE: rc 0; наибольший файл 123 строки (`wc -l`)
