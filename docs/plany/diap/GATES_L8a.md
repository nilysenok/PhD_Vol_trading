# GATES — L8a: правки круга 1 по таблицам L6 (подход A, S5/S6), kodir, 04.12.2026

Задание: `docs/plany/diap/zadaniya/L8a_pravki_l6.md`. Блок владельца Д-006.

## G1 — генератор строит все таблицы
CHECK: python3 scripts/diap/l6_a_tablicy.py
EXPECT: код 0
EVIDENCE: код 0; l6_svod 26, opredeleniya 18, po_tikeram 68, parametry 170, po_godam 10, spravochnye 111, fig41_sverka 10, vhody 12 строк

## G2 — сверка с печатью и с записанными таблицами
CHECK: python3 scripts/diap/l6_a_tablicy.py --check
EXPECT: последняя строка OK
EVIDENCE: код 0; «параметры: V0 = L4 на 2022–2025: 136 из 136; ключей V0 за 2026: 34»; последняя строка OK; --check-svod: «P1: 13 строк; P2: 13 строк; пустых полей: 0», OK

## G3 — параметры: 170 строк, 68 строк по тикерам с непустым столбцом параметров
CHECK: python3 -c "import pandas as pd; a=pd.read_csv('docs/plany/diap/tables/l6_parametry.csv'); b=pd.read_csv('docs/plany/diap/tables/l6_po_tikeram.csv'); print(len(a), len(b), int(b['parametry_po_godam'].isna().sum()))"
EXPECT: 170 68 0
EVIDENCE: «170 68 0»

## G4 — тесты L6
CHECK: python3 -m pytest tests/diap -q -k l6
EXPECT: passed, 0 failed, число тестов не меньше прежних 22
EVIDENCE: 49 passed, 95 deselected in 1.58s (было 22; новые: test_l6_ceny 4, test_l6_vhod 10, test_l6_godam 13). Подложенные ошибки в памяти пойманы: S6 схема печати = равные веса; корреляция по total; обрезка поздних дат вместо отказа; ставка без проверки покрытия; сдвиг позиции в vybrat_period; период на неделю шире; сдвиг цен на бар

## G5 — --stavka с файлом, не покрывающим период, — отказ, код 2
CHECK: python3 scripts/diap/l6_a_tablicy.py --stavka docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv; echo "код $?"
EXPECT: сообщение об отказе, код 2
EVIDENCE: «ОТКАЗ: --stavka …: есть даты после 2026-02-03 (…); ряд начинается 2024-10-28, период расчёта — с 2022-01-03: ставка до начала файла не определена, подставлять первое значение нельзя — расчёт отказан»; код 2

## G6 — l6_svod: П1 вне ±5 % только «сделок в год» S5; значения шести показателей прежние (кроме Шарпа S6 = 2,0571 по схеме печати)
CHECK: отбор строк П1 с v_predelah_5pct == «нет» из l6_svod.csv; значения Шарпа
EXPECT: одна строка S5 sdelok_v_god; S6 Шарп 2,0571; остальное как в P4_VERDIKT п. 1
EVIDENCE: «S5 sdelok_v_god 0,7414 (+5,909 %)» — единственная; Шарп S5 1,2794, S6 2,0571; сверено со всеми значениями П1 в P4_VERDIKT п. 1 (доходность 1,8438; экспозиция 1,066; просадка −1,8653; доля 57,8067; S6 3,7054 / 3,086 / 1,9724 / −4,6641 / 61,3842; корреляция 0,2130); П2 S5 1,3108 / 63,689 / 1,0449 — те же

## G7 — изменены только файлы владения
CHECK: git status --short -uall
EXPECT: из моих — scripts/diap/l6_*, tests/diap/test_l6_*, docs/plany/diap/tables/l6_*, L6_OTCHET.md, GATES_L8a.md
EVIDENCE: мои: scripts/diap/l6_{a_tablicy,param,raschet,sverka,tabl,vhod}.py (l6_param.py — новый), tests/diap/test_l6_{tablicy,ceny,vhod,godam}.py (три новых), tables/l6_*.csv, L6_OTCHET.md, GATES_L8a.md; l2_*, l3_*, l7_*, legacy, .claude — не тронуты (l7_* и GATES_L8b правит другой агент; ZHURNAL.md был изменён до меня)

## ABANDON

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
