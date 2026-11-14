# GATES_TA_DOC_T — тестировщик листа TA-DOC (Ж-269; `S_TA_SPEC.md` разд. 6.5–6.7, 10; гейт O.G2 из `GATES_TA.md`)
Файлы: `tests/test_s18_ta_doc.py`, `test_s18_ta_doc_mut.py`, `test_s18_ta_doc_mut2.py`, `test_s18_ta_doc_src.py`; помощники `tests/s18_ta_doc_helpers.py`, `s18_ta_doc_mut_helpers.py`. Мутанты — только копии каталога отчётов и CHECKPOINT в tmp_path; боевые файлы читаются (sha до/после, № 145).
Замечание о методе: `ta_doc.check` сравнивает файл с `build(d)`, а не с `current`; изолированные мутанты подменяют `D.build`, иначе ловило бы сравнение с пересборкой, а не правила (проверено: базовая копия чиста, согласованные мутанты ловятся правилами сверки, не хэшем).

## T1 — тесты на коде автора
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_doc.py tests/test_s18_ta_doc_mut.py tests/test_s18_ta_doc_mut2.py tests/test_s18_ta_doc_src.py -q
EXPECT: все прошли
EVIDENCE: 55 passed, 1 xfailed (14.11 ~10:30); `python3 -W ignore -m models_v2.s18.ta_doc --check` → «ok»

## T2 — TA-M15 «лучше» при Δ ≥ 0
CHECK: pytest -k "better_at_delta or numerically_better or verdict_text_only"
EXPECT: `ta_doc.check` непуст на копии
EVIDENCE: прошли (изолированно — правило «вердикт S-RCK ≠ коду»; согласованно по sha — «в таблице … ≠ коду …»)

## T3 — TA-M15 «подтверждено» при p ≥ 0,05
CHECK: pytest -k "confirmed_at_p or not_confirmed_dropped"
EVIDENCE: прошли (p Холма 0,2; p SPA 0,18; согласованный sha)

## T4 — TA-M15 «да» не при TA-DEC-1
CHECK: pytest -k "yes_with or answer_yes or dec_changed or eval_key_answer or h_ta1_flipped"
EVIDENCE: прошли; флаги: «TA-DEC в таблице/ключе ≠ коду по Δ и наборам», «ответ «да» не при TA-DEC-1»

## T5 — подменённое число (№ 125)
CHECK: pytest -k "number_in"
EVIDENCE: прошли

## T6 — число вписано в генератор (№ 151, сканер)
CHECK: pytest tests/test_s18_ta_doc_src.py
EVIDENCE: прошли (7 мутантов-источников ловятся; генератор чист; вердикт — функцией по Δ и p)

## T7 — ответ 1 не из первой строки `AMD_REPORT.md`; первая строка не по разд. 6.5
CHECK: pytest -k "amd_answer or first_line"
EVIDENCE: прошли

## T8 — `--check` пишет (№ 123, TA-M10)
CHECK: pytest -k "writing_check or check_reads_only or cli_check"
EVIDENCE: прошли (мутант: `load` внутри `check` пишет файл — ловится хэшем и шпионом записи)

## T9 — запрещённые формулировки разд. 6.5
CHECK: pytest -k forbidden_claims
EVIDENCE: «эквивалентны», «независимое подтверждение», «полезен», «S-RCK заменяется на S-TA» — пойманы (автор добавил правило замены; метка xfail снята, 14.11).

## Реестр
закрыто 9 из 9; ABANDON: 0
