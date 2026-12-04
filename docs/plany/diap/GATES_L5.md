# GATES — L5 правки по вердиктам П2 и П3, kodir, 04.12.2026

Задание: `docs/plany/diap/zadaniya/L5_pravki_po_verdiktam.md`. Команды — из корня копии `PhD_Vol_trading_gl3v_diap`.

## G1 — причина S5 C и S5 D в l2_metriki — «численно неустойчива»
CHECK: python3 scripts/diap/l2_metriki.py --check (последняя строка; grep -c "численно неустойчива")
EXPECT: OK; строк с формулировкой ≥ 2 (S5 C и S5 D)
EVIDENCE: rc=0, последняя строка «OK», grep -c = 2

## G2 — таблица неустойчивости W3: 20 зёрен и 4 регуляризации для S5 C и S5 D
CHECK: python3 scripts/diap/l2_w3_shum.py --pisat; группировка tables/l2_w3_neustojchivost.csv по (podhod, tip)
EXPECT: на C и D по 20 «shum_1e-15», 4 «regulyarizaciya», 1 сводка
EVIDENCE: C: regulyarizaciya 4, shum_1e-15 20, svodka_shum 1; D: то же. C 0,593…1,533; D 0,935…1,469

## G3 — l4_svod.py отдельной командой
CHECK: python3 scripts/diap/l4_svod.py --vyhod docs/plany/diap/vyhod/l4 --prognozy …/vpred_aligned.parquet; без аргументов
EXPECT: таблица 10 строк, rc=0; без аргументов — справка, rc=2
EVIDENCE: 10 строк (S5/S6 × A, B, B_v41, C, D), rc=0; без аргументов rc=2; svod.csv побайтно равен прежнему (diff пуст)

## G4 — pereschet --bez-rascheta --svod работает
CHECK: python3 scripts/diap/pereschet.py --prognozy …/vpred_aligned.parquet --vyhod docs/plany/diap/vyhod/l4 --bez-rascheta --svod
EXPECT: rc=0
EVIDENCE: rc=0, «позиции: 164092 строк», таблица 10 строк; манифест принят, `git status` по vyhod/l4 чист

## G5 — тесты
CHECK: python3 -m pytest tests/diap -q -k "not integr" -W ignore
EXPECT: passed, 0 failed
EVIDENCE: 57 passed, 1 deselected

## G6 — в L3_OTCHET нет утверждения «на SBER не изменились ⇒ нет заглядывания»
CHECK: grep -n SBER docs/plany/diap/L3_OTCHET.md
EXPECT: SBER только в описании интеграционного теста выравнивания; вывод П3 об отборе — на месте
EVIDENCE: строки 19 (ветка 2026), 49 (вывод П3: утверждение «на SBER не изменились» снято), 52 (интеграция выравнивания)

## G7 — изменены только файлы владения
CHECK: git status --short -uall
EXPECT: только файлы владения (плюс ранее неотслеживаемые П2/П3/задание)
EVIDENCE: изменены L2/L3/L4_OTCHET.md, tables/l2_svod.csv, l2_metriki.py, l2_vesa.py, l4_svod.py, test_l3_bezzagljad.py, test_l4_b_svod.py; новые: GATES_L5.md, l2_w3_neustojchivost.csv, l2_w3_shum.py, test_l2_w3_shum.py

## G8 — два определения равных весов и доля прибыльных без бумаг без позиций в l2_svod.csv
CHECK: grep -c "stage5b" docs/plany/diap/tables/l2_svod.csv; grep -c "без позиций" docs/plany/diap/tables/l2_svod.csv
EXPECT: ≥ 1 и ≥ 1
EVIDENCE: grep -c stage5b = 13, grep -c «без позиций» = 16; S5 A без бумаг без позиций 70,19 %

## G9 — L4_OTCHET: п. 10 (f, формула, опорная медиана) добавлен
CHECK: grep -c "0,0003" docs/plany/diap/L4_OTCHET.md
EXPECT: ≥ 1
EVIDENCE: grep -c = 1

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0
