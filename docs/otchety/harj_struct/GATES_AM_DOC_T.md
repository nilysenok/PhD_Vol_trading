# GATES_AM_DOC_T — тестировщик листа AM-DOC (13.11.2026)

Тесты: `tests/test_s18_am_doc.py`, `tests/test_s18_am_doc_mut.py`, `tests/test_s18_am_doc_src.py`, помощники `tests/s18_am_doc_helpers.py`.
Общий прогон: `python3 -m pytest tests/test_s18_am_doc.py tests/test_s18_am_doc_src.py tests/test_s18_am_doc_mut.py -q -W ignore` → `39 passed in 4.79s` (код 0).

| id | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| T1 | `pytest tests/test_s18_am_doc.py tests/test_s18_am_doc_src.py -q` | все прошли на коде автора | прошли (в составе 39 passed) |
| T2 | `pytest tests/test_s18_am_doc_mut.py -q` | все мутации пойманы (`check` непуст) | прошли (в составе 39 passed) |
| T3 | `test_first_line_is_mark_exactly`, `test_second_line_per_6_5_and_zh268_p5` | прошли | прошли |
| T4 | `test_every_decimal_in_report_comes_from_tables_or_keys` (независимый разбор) | прошёл | прошёл |
| T5 | подмена числа в отчёте / CSV (с sha и без) / ключе | пойманы | пойманы |
| T6 | «да» или AM-DEC-1 при DEC-0; admitted = True; «(а) пройден» | пойманы | пойманы |
| T7 | число вписано в генератор (`test_s18_am_doc_src.py`) | сканер ловит мутантов, генератор чист | прошли |
| T8 | «восстановлены» без отрицания; «независимое подтверждение»; «эквивалентны» | пойманы | пойманы (часть — сверкой с пересборкой, не отдельным правилом) |
| T9 | раздел «что не делалось» удалён / утверждает, что QLIKE считалась | пойманы | пойманы (сверкой с пересборкой и порядком разделов) |
| T10 | `--check` только читает (шпион записи, CLI sha до/после, боевые файлы autouse) | прошли | прошли |
