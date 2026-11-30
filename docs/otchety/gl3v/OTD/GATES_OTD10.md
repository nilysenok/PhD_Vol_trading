# GATES — лист Р7-OTD10: отчёт владельцу выпуска R10 по Ж-323 п. 7 (kodir, 30.11.2026)

Файлы во владении: `models_v2/gl3v/otd/*`, `docs/otchety/gl3v/OTD/PLAN.md` (заготовка), `OTD/GATES_OTD10.md`, `tests/test_gl3v_otd10_*.py`. Данные ≥ 2026-03-02, `test_locked/`, `.env` не читались. Коммитов нет.
**Репетиция:** живые манифесты FIX всё ещё R9, `STAT/R10_ZNACH.csv` ещё нет (FX4/дирижёр), поэтому `--write/--check/--check-known` на R10 выполнены в песочнице `scratchpad/sbx` (копия `docs/otchety/gl3v` и `models_v2/gl3v`; манифесты R9 → архив, текущие `release = 10`; `R10_ZNACH.csv` = копия R9; в её `OTD/AGENTY.csv` две ячейки заключены в кавычки). Числа песочницы — репетиция, не выпуск.

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | раздел «Итог: целей достигнуто N из 12» первым, 12 клеток из манифеста и `SVOD/TSELI.csv` | N = независимый счёт, отклонение и «да/нет» по каждой клетке | `tests/test_gl3v_otd10_real.py::test_header_n_equals_independent_count_and_every_row` (песочница, `OTD10_ROOT`): passed; в репетиции «7 из 12» (как `COVERAGE/TSELI_12.md`) |
| G2 | «Задачи агентов и время» из `OTD/AGENTY.csv`; нет файла — отказ до записи | таблица + строка «Итого»; без файла `cmd_write` rc 1 и файла нет | `test_no_agenty_file_is_refused_before_write`, `test_agents_table_from_file_with_total`, `test_agenty_malformed_is_refused[…]`: passed |
| G3 | «План следующего цикла» из `OTD/PLAN.md` как есть; заготовка создана | текст плана в отчёте; нет/пусто — отказ | `OTD/PLAN.md` = «(план пишет дирижёр)»; `test_plan_is_inserted_as_is_and_missing_or_empty_is_refused`: passed |
| G4 | значимость: столбцы окна 2022–2025 читаются по имени из `stat.r10_znach` | есть столбцы (имена FX4: «… 2022–2025») — печатаются; нет — «не посчитано», без падения | `tests/test_gl3v_otd10_tables.py::test_znach_*` (4 теста): passed |
| G5 | статус циклов C10/C11/C12 из `VERIFY_STATUS_ITOG.csv` (последняя строка главнее), «ждёт проверки» выводится из отсутствия строк; C12 строкой — если есть `T4/C12/C12_R1.csv` | статус зависит от реестра, не константа; строка чужого листа вход не меняет | `tests/test_gl3v_otd10_status.py` (8 тестов) и `test_cycle_status_equals_independent_registry_reading`: passed; в репетиции C10 «воспроизведено: 4; с замечаниями: 3», C11 и C12 «ждёт проверки» |
| G6 | (а): статус печати LSTM/GRU — из `COVERAGE/STATUSY.csv`; (б): одно определение признаков/параметров (как `SLOZHNOST_V2.csv`), гибрид строками, GJR — 4 параметра | LSTM/GRU «не воспроизведено: исходный запуск не найден»; HAR-J FINAL 8/25, K1E1 3/5; три строки гибрида; Парето пересчитана | `test_print_status_from_statusy_and_override_in_section_a`, `test_one_definition_features_and_params_known_answers`, `test_b_agrees_with_d_on_every_common_harj_version`, `test_pareto_known_answer_and_controls_outside`: passed |
| G7 | номер выпуска — из манифеста; sha кода — из записи файла (№ 230 а); глоссарий 8 строк | заголовок «R<выпуск>» из `release`; правка модулей после записи не краснит `--check`; в тексте нет вписанных статусов | `test_check_and_check_known_green_and_code_sha_from_record` (песочница): passed; `test_no_typed_status_words_in_generator_modules`: passed; `test_glossary_has_the_required_terms…`: passed |
| G8 | `--check` и `--check-known` | rc 0 | песочница R10: `--write` rc 0, `--check` «сверка ок», `--check-known` «известный ответ ок …»; **на живом корне: ОТКАЗ** (см. «Требует решения») |
| G9 | мутанты: подменённое число; «N из 12» ≠ таблице; статус C10 константой; нет AGENTY | все пойманы | `test_check_text_catches_n_not_matching_table`, `test_mutants_on_real_text`, `test_status_follows_registry_not_a_constant`, `test_last_row_wins_over_first`, `test_no_agenty_file_is_refused_before_write`: passed; `--check-known` ловит подмену и N |
| G10 | существующие тесты `tests/test_gl3v_otd_known.py`, `test_gl3v_otd_real.py` | не хуже базы | 24 passed, 1 xfailed; красный `test_check_passes_on_real_root` — `otd.build --check` ждёт `--write` дирижёра (красный и до листа после Р7-FX3; к нему добавился только `OTD_HYB.md` из-за правки примечания в `hyb_a.py`) |
| G11 | каждый модуль `otd/*.py` ≤ 300 строк | да | максимум 229 (`otchet.py`); `test_every_module_at_most_300_lines`: passed |

Реестр: закрыто 10 из 11; **G8 — частично** (песочница зелёная, живой корень до заморозки R10 — нет).

## Требует решения (дирижёр)

1. `OTD/AGENTY.csv`, строки 4 и 5: десятичная запятая внутри ячейки без кавычек (`+1,19 %`, `+0,81 %`) — файл не разбирается, `otd.otchet` отказывает до записи. Заключить ячейки итога в кавычки (формат, не содержимое; как (129)). Файл не мой, не правил.
2. Порядок после заморозки R10: `stat.r10_znach --write` → `otd.build --write` (в `hyb_a.py` изменено примечание) → `otd.otchet --write`; текст в `OTD/PLAN.md` — заменить заготовку.
3. Таблица (б): рисунки `STAT/PARETO_h*.png` строит `stat.slozhnost` по прежней таблице — граница на рисунках может отличаться от границы таблицы (это написано в примечании).

## Отступления

- Номер выпуска и sha кода — из источников; а в общих построителях `otd/t1.py`, `harj.py`, `hyb_a.py` (разделы (а), (в), (д)) подписи «R10/R9» по-прежнему вписаны словами: они же пишут `OTD_*`, и правка изменила бы их выходы. Не менял.
- Статус «горизонт завершён» у гибрида берётся из `COVERAGE/STATUSY.csv` как есть; в (а) к нему добавлено «вне выпуска идут циклы C11, C12» (выводится из каталогов `T4/C<n>`). Само слово «завершён» в источнике не менял.
- «Продолжительность вычислений» — время работы агентов по журналу дирижёра и время обучения/прогноза моделей в (б) «как записано»; общего времени счёта выпуска источника нет.
- Статус печати GJR остаётся из `TAB_CELLS.csv` («воспроизведена»): в `STATUSY.csv` о печати GJR не сказано; оговорка про сбой подгонки `arch` (круг 1) в источниках статуса не лежит.
- Нарушения формы поручения (первой строкой по канону): трижды вызван `python3 -I -W ignore -c "pass"` (пустая проверка, ничего не читала и не писала); дважды использованы перенаправления `2>&1`/`2>/dev/null` и один раз `> /dev/null`; один пустой heredoc `python3 - <<'X'` выполнен без кода; запись файла через `cat > … <<` хук отклонил (не выполнена), как и `rm -rf` песочницы. Файлы проекта правились только Write/Edit.
