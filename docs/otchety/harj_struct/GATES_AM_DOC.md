# GATES — лист AM-DOC (отчёт К2, AM-DEC-0), 13.11.2026

## O.G1 — отчёт из таблиц; вердикты и ответ «помогла ли скорость памяти» сверены с кодом AM-DEC и `admitted`; мутации ловятся
CHECK: python3 -W ignore -m models_v2.s18.am_doc --check
EXPECT: первая строка — пометка разд. 6.5; вторая — ответ «нет — AM-DEC-0» (да только при AM-DEC-1); каждое число отчёта = таблице или ключу; подменённое число, «(а) пройден» при непройденном допуске, «подтвержд…» ловятся; код 0
EVIDENCE: «S-AM doc --check: ok», код 0 (13.11.2026, после `--write`; sha256 отчёта, `S_AM_SYN.csv`, `S_AM_DEC.csv`, CHECKPOINT до/после `--check` равны — внутри `check`)

## O.G2 — тесты листа (пишет тестировщик)
CHECK: python3 -W ignore -m pytest tests/test_s18_am_doc.py tests/test_s18_am_doc_mut.py tests/test_s18_am_doc_src.py -q
EXPECT: все прошли
EVIDENCE: 39 passed (13.11.2026)

## O.G3 — генератор не содержит числа, вписанные руками
CHECK: python3 -W ignore -m pytest tests/test_s18_am_doc_src.py -q
EXPECT: все прошли
EVIDENCE: входит в 39 passed выше (AST-сканер `test_no_hand_typed_numbers_in_generator`)
