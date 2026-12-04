# GATES — L2 метрики S5/S6, kodir, 04.12.2026

## G1 — расчёт и сверка S5/S6 (подходы A–D) исполняются полностью
CHECK: python3 scripts/diap/l2_metriki.py --check
EXPECT: OK (код 0)
EVIDENCE: последняя строка `OK`, код 0 (04.12, после правок)

## G2 — то же для подходов B, C, D
CHECK: python3 scripts/diap/l2_metriki.py --check --podhody BCD
EXPECT: OK
EVIDENCE: `OK`, код 0

## G3 — устойчивость Шарпа
CHECK: python3 scripts/diap/l2_ustojchivost.py --check
EXPECT: OK
EVIDENCE: `OK`, код 0 (S5 A: база 1,217; без 1 сделки 1,112..1,260; без 5 лучших 0,805)

## G4 — тесты
CHECK: python3 -m pytest tests/diap -q -k l2
EXPECT: passed, 0 failed
EVIDENCE: 13 passed, 23 deselected (23 — тесты L3 другого агента)

## G5 — мутации ловятся (копии в scratchpad, рабочий код не тронут)
CHECK: pytest в копиях с мутацией: ddof=0 (mut1), комиссия на одну сторону (mut2), сдвиг цены на день (mut3), разворот как одна сделка (mut4)
EXPECT: в каждой копии есть падение
EVIDENCE: mut1 1 failed (test_sharpe_trading_uses_ddof1); mut2 4 failed; mut3 1 failed (test_mutacii); mut4 1 failed (test_mutacii: 1 == 2)

## G6 — изменены только файлы владения
CHECK: git status --short (без индексных A других агентов)
EXPECT: новые только scripts/diap/l2_*, tests/diap/test_l2_*, tests/diap/__init__.py, docs/plany/diap/tables/l2_*, L2_OTCHET.md, GATES_L2.md
EVIDENCE: мои файлы — scripts/diap/l2_*.py, tests/diap/test_l2_metriki.py, tests/diap/__init__.py, tables/l2_*.csv (6), L2_OTCHET.md, GATES_L2.md; остальные `??` (GATES_L1/L3, l3_*, pereschet.py, conftest, l3_progon.log) — чужие

## G7 — таблицы
CHECK: ls docs/plany/diap/tables/l2_*.csv
EXPECT: l2_svod, l2_po_bumagam_godam, l2_sdelki, l2_sdelki_svod, l2_ustojch_sdelki, l2_ustojch_bumagi
EVIDENCE: 6 файлов (svod 19 строк, po_bumagam_godam 544, sdelki 729, sdelki_svod 164)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
