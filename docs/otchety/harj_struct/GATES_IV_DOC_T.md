# GATES_IV_DOC_T — тестировщик листа IV-DOC (S-IV-DOC), 13.11.2026

Владение: `tests/test_s18_iv_doc.py`, `tests/test_s18_iv_doc_src.py`, этот файл. Код автора (`models_v2/s18/iv_doc*.py`) не правится. Мутации — на копиях в tmp_path; боевые `S_IV_*.csv`, `S_IV_REPORT.md`, CHECKPOINT только читаются.
API сверен с кодом автора: `check(rep, ckpt) -> list`, `current(rep, ckpt) -> str`, константы `E.REPORT`, `E.OUTS`, `E.MARK`, `E.KEY` из `iv_eval`.
Единственная правка после первого прогона: `sha_all` берёт только файлы (`is_file()`), ошибка теста (подкаталог `s_d_scripts`).
Дефектов кода автора не найдено; xfail не потребовались.

Общая команда: `python3 -m pytest tests/test_s18_iv_doc*.py -q` — «22 passed» (13.11).

| id | требование | CHECK (-k) | EXPECT | EVIDENCE |
|---|---|---|---|---|
| T1 | чистая копия: `check == []`; чтение без записи; sha до/после равны | `clean or read_only` | passed | passed (в 22 passed) |
| T2 | CLI `--check` на боевых файлах: код 0, sha не изменились (№ 123) | `cli` | passed | passed |
| T3 | подменённое число в отчёте и CSV (№ 125, 138) | `substituted` | passed | passed |
| T4 | «лучше/хуже», знак Δ (№ 140) | `flipped` | passed | passed |
| T5 | вердикт/IV-DEC не согласован с Δ и p при пересчитанном sha (№ 158, 182 б) | `consistent_sha or decision_code` | passed | passed |
| T6 | запрещённые слова без отрицания ловятся, с отрицанием нет | `words` | passed | passed |
| T7 | первая строка и порядок разделов | `first_line or order` | passed | passed |
| T8 | число не вписано в генератор (AST-сканер + мутант) | `tests/test_s18_iv_doc_src.py` | passed | passed |

Закрыто 8 из 8.
