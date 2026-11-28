# GATES — Р4-T2TAB (таблицы главы 2), 28.11.2026

Отступления: (1) файл гейтов записан после первого черновика кода (до первого запуска); (2) в трёх командах проверки в хвосте был `2>&1` (запрещённая форма) — вывод только читался, файлов не писал.

## G1. Генератор пишет 11 CSV, CH2_TABLES.md и SNAPSHOT.json
CHECK: python3 -m models_v2.gl3v.t2tab.build --write
EXPECT: «записано таблиц: 11», rc 0
EVIDENCE: «записано таблиц: 11 в docs/otchety/gl3v/TAB/CH2», rc 0 (28.11)

## G2. `--check` зелёный и ничего не пишет
CHECK: python3 -m models_v2.gl3v.t2tab.build --check; tests/test_gl3v_t2tab_flow.py::test_check_green_and_writes_nothing
EXPECT: «t2tab --check: OK», rc 0; байты и mtime файлов не изменились
EVIDENCE: «t2tab --check: OK»; тест пройден

## G3. Тесты листа
CHECK: python3 -m pytest tests/test_gl3v_t2tab_rv.py tests/test_gl3v_t2tab_nn.py tests/test_gl3v_t2tab_flow.py -q
EXPECT: все проходят
EVIDENCE: «28 passed in 1.02s»

## G4. Таблица 2.7 — 17 бумаг + ИТОГО, 2017–2025, ни одной даты ≥ 2026
CHECK: tests/test_gl3v_t2tab_rv.py (известный ответ, мутант «строка 2026», реальная таблица)
EXPECT: pass
EVIDENCE: пройдены (в составе 28); реальная таблица: 18 строк, first ≥ 2017-01-03, last = 2025-12-30

## G5. Таблица 2.5 (модели): фактическое число признаков и причина у каждой итоговой модели; числа идут из снимка
CHECK: tests/test_gl3v_t2tab_flow.py::test_models_table_follows_snapshot_n_inputs, ::test_every_final_model_has_fact_and_reason, ::test_no_result_number_is_typed_into_generator
EXPECT: pass
EVIDENCE: пройдены

## G6. Таблица 2.8 — по трём h, диапазоны и итоговые параметры
CHECK: tests/test_gl3v_t2tab_flow.py::test_gbm_three_horizons
EXPECT: pass
EVIDENCE: пройден

## G7. Таблица 2.9 — число параметров по архитектуре = SLOZHNOST (55617 / 41729), отклонения помечены
CHECK: tests/test_gl3v_t2tab_nn.py
EXPECT: pass
EVIDENCE: пройдены

## G8. Файл ≤ 200 строк, функция ≤ 40
CHECK: tests/test_gl3v_t2tab_flow.py::test_sizes
EXPECT: pass
EVIDENCE: пройдены (макс. файл — build.py, 129 строк)

## G9. `--check` не зависит от переизданных манифестов FIX/SLOZHNOST
CHECK: tests/test_gl3v_t2tab_flow.py::test_check_independent_of_reissued_manifests
EXPECT: pass (при подменённых sha живых манифестов и запрете их чтения — зелёный)
EVIDENCE: пройден

ABANDON: нет. Частично закрытые таблицы — см. CH2_TABLES.md (статус по таблицам).
