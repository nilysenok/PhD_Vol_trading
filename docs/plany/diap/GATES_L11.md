# GATES — L11 правки круга 2: отчёт владельцу OTCHET_A.md (подход A), kodir, 04.12.2026

Задание: `docs/plany/diap/zadaniya/L11_pravki_krug2_otchet.md`. Команды — из корня копии `PhD_Vol_trading_gl3v_diap`.

## G1 — отчёт собирается
CHECK: python3 scripts/diap/l9_otchet.py
EXPECT: код 0, «записан …»
EVIDENCE: «записан …/docs/plany/diap/OTCHET_A.md», код 0 (480 строк)

## G2 — файл равен пересборке
CHECK: python3 scripts/diap/l9_otchet.py --check
EXPECT: OK
EVIDENCE: OK (код 0; также шаг «l9 --check» в a_proverka.py)

## G3 — тесты l9
CHECK: python3 -m pytest tests/diap -q -k l9
EXPECT: passed, 0 failed
EVIDENCE: 61 passed, 187 deselected (test_l9_otchet.py, test_l9_znacheniya.py, test_l9_glavnoe.py; test_l9_pomoshch.py — помощники). Мутация «в таблице 6 периоды переставлены» (l9_razdely_b.py) — 2 failed (test_tablica6_vse_stroki_s5_i_s6, test_tablica6_perestanovka_periodov_i_shem_lovitsya); возвращено, 61 passed

## G4 — вся цепочка
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: итог OK, код 0, все шаги OK
EVIDENCE: OK: l7 --sverka (3 с); OK: l7 --check (3 с); OK: l6 --check (3 с); OK: l9 --check (0 с); OK: pytest tests/diap -k 'not integr' (36 с); итог «OK»; код возврата 0 (повторный запуск с echo $?)

## G5 — в отчёте нет «nan» и «нет данных»
CHECK: grep -c -i -E 'nan|нет данных' docs/plany/diap/OTCHET_A.md
EXPECT: 0
EVIDENCE: 0

## G6 — чисел с десятичной точкой вне раздела «Где лежит» нет
CHECK: python3 (текст до «## 11. Где лежит», re [0-9]\.[0-9])
EXPECT: 0
EVIDENCE: decimal points: 0

## G7 — пять ячеек второго круга округлены верно (из 6-значных значений таблиц)
CHECK: python3 -I (Decimal, ROUND_HALF_UP от строки CSV; сравнение с ячейкой отчёта)
EXPECT: 5 из 5 совпали
EVIDENCE: S6 2023 схема печати 2,219 (2.219457); S6 2025 равные веса 1,562 (1.561855); S5 ALRS торговый Шарп П1 0,563 (0.563464); S6 V1 П2 равные веса −0,313 (−0.312799); S6 V2 П1 схема печати 2,088 (2.087752) — 5 из 5 OK

## G8 — в git status только файлы владения
CHECK: git status --short -uall (сравнение с составом до начала)
EXPECT: мною изменены/созданы только scripts/diap/l9_*.py, tests/diap/test_l9_*.py, OTCHET_A.md, GATES_L11.md
EVIDENCE: изменены: OTCHET_A.md, l9_format.py, l9_otchet.py, l9_razdely_a.py, l9_razdely_b.py, test_l9_otchet.py; новые: l9_glavnoe.py, l9_konec.py, l9_parametry.py, test_l9_glavnoe.py, test_l9_pomoshch.py, test_l9_znacheniya.py, GATES_L11.md. Остальные строки статуса (l6_/l7_, tables, L10) были до начала работы

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
