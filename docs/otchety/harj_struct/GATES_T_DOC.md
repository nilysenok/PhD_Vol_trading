# GATES — S-T-DOC (отчёт пилота N1.6 из таблиц), kodir, 12.11.2026

Спецификация: `S_T_SPEC.md` разд. 9.4–9.6, 11.5. Задание: `docs/zadaniya/2026-11-12_t_doc_kodir.md`. Отчёт — `S_TL_REPORT.md` (не `S_T_REPORT.md`: имена S_T_* принадлежат этапу Ж-256). Владение: `models_v2/s18/t_doc*.py`, `S_TL_REPORT.md`, этот файл. O.G2 (pytest) закрывает дирижёр.

## O.G1 — отчёт собран из таблиц: числа = таблицам; у каждой таблицы границы дат и n; первая строка с пометкой разд. 9.6; раскрытие W.G6 (б) раньше таблиц и выводов; формулировки разд. 9.4; только чтение
CHECK: python3 -W ignore -m models_v2.s18.t_doc --check
EXPECT: «S-T doc --check: ok», код 0
EVIDENCE: «S-T doc --check: ok», код 0 (12.11, после последней записи отчёта)

## O.G3 — отчёт записан генератором, повторная запись даёт тот же файл
CHECK: python3 -W ignore -m models_v2.s18.t_doc --write; shasum -a 256 docs/otchety/harj_struct/S_TL_REPORT.md; python3 -W ignore -m models_v2.s18.t_doc --write; shasum -a 256 docs/otchety/harj_struct/S_TL_REPORT.md
EXPECT: «записано S_TL_REPORT.md» дважды; два одинаковых sha256
EVIDENCE: «записано S_TL_REPORT.md» ×2; sha256 2f17f29e01341793430abbc74024aba6ff11f611e873bd97e1086f252d48bfa2 оба раза

## O.G4 — прежний этап не тронут (файлы Ж-256 не новее этого файла гейтов; в git они не отслеживаются, `git status` не показателен)
CHECK: find docs/otchety/harj_struct/S_T_REPORT.md docs/otchety/harj_struct/S_T_TABLE.csv docs/otchety/harj_struct/S_T_YEARS.csv docs/otchety/harj_struct/S_T_SLICES.csv docs/otchety/harj_struct/S_T_TRIMSETS.csv models_v2/s18/t_table.py models_v2/s18/t_slices.py models_v2/s18/t_report.py models_v2/s18/t_chk.py -newer docs/otchety/harj_struct/GATES_T_DOC.md
EXPECT: пустой вывод
EVIDENCE: пустой вывод (проверено после всех записей, до этой правки файла гейтов)

## O.G5 — файлы ≤ 200 строк, py_compile
CHECK: wc -l models_v2/s18/t_doc*.py; python3 -m py_compile models_v2/s18/t_doc.py models_v2/s18/t_doc_fmt.py models_v2/s18/t_doc_s1.py models_v2/s18/t_doc_s2.py models_v2/s18/t_doc_s3.py
EXPECT: каждый файл ≤ 200 строк; py_compile без вывода, код 0
EVIDENCE: 138 / 63 / 99 / 97 / 109 строк; py_compile код 0

## O.G2 — pytest (закрывает дирижёр)
CHECK: python3 -m pytest tests/test_s18_t_doc*.py -q
EXPECT: все прошли
EVIDENCE: pending — вне владения кодера (тесты пишет тестировщик; `tests/` не правился). Справочно: хук запустил `tests/test_s18_t_doc.py` — 22 passed

## Реестр
закрыто 4 из 5 (O.G2 — дирижёр); ABANDON: 0; pending: 1
