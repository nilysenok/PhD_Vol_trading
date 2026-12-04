# GATES — L6 подход A: итоговые таблицы S5/S6, kodir, 04.12.2026

## G1 — генератор строит все таблицы (пять требуемых + l6_parametry, fig41_sverka, vhody)
CHECK: python3 scripts/diap/l6_a_tablicy.py
EXPECT: код 0; записаны l6_svod, l6_opredeleniya, l6_po_tikeram, l6_parametry, l6_po_godam, l6_spravochnye
EVIDENCE: код 0; l6_svod.csv 26 строк, l6_opredeleniya.csv 18, l6_po_tikeram.csv 68, l6_parametry.csv 136, l6_po_godam.csv 10, l6_spravochnye.csv 75, l6_fig41_sverka.csv 10, l6_vhody.csv 11

## G2 — --check: П1 совпадает с per_ticker_stats.csv, msp_results.csv, perstrat_results.csv, l2_ustojch_bumagi.csv
CHECK: python3 scripts/diap/l6_a_tablicy.py --check
EXPECT: последняя строка OK
EVIDENCE: код 0; «S5: общих строк 18021, только wf 0, только L4 0, max|Δpos| 0.0e+00, max|Δgross| 0.0e+00» (S6 так же); цены: max 4.99e-09 (П1/П2, S5/S6); последняя строка OK

## G3 — в l6_svod.csv 13 строк на период, otklonenie_pct и оба флага заполнены
CHECK: python3 scripts/diap/l6_a_tablicy.py --check-svod
EXPECT: 13 строк на период, пустых 0, OK
EVIDENCE: «P1: 13 строк; P2: 13 строк; пустых полей: 0» и OK, код 0

## G4 — тесты L6 на синтетике и мутации (шесть показателей; сдвиг на день, комиссия ×10, знак, ddof=0, пропуск хвоста 2026)
CHECK: python3 -m pytest tests/diap -q -k l6
EXPECT: passed, 0 failed
EVIDENCE: 22 passed, 66 deselected in 1.90s

## G5 — вход с датой > 03.02.2026 отвергается (тест); в расчёте таких строк 0
CHECK: python3 -m pytest tests/diap -q -k "l6 and data"
EXPECT: passed
EVIDENCE: 2 passed, 86 deselected (test_l6_data_pozdnee_granicy_otkaz: ValueError в proverit_daty, metriki_bumagi, portfel_vesa; test_l6_data_pozdnie_stroki_ne_chitayutsya: строки после 03.02 не читаются)

## G6 — в рабочей копии изменены только файлы владения
CHECK: git status --short -uall (файлы L6)
EXPECT: scripts/diap/l6_*, tests/diap/test_l6_*, docs/plany/diap/tables/l6_*, L6_OTCHET.md, GATES_L6.md
EVIDENCE: новые файлы L6 — только эти (scripts/diap/l6_{a_tablicy,raschet,sverka,tabl,vhod}.py, tests/diap/test_l6_tablicy.py, tables/l6_*.csv ×8, L6_OTCHET.md, GATES_L6.md); прочие `??`/` M` (ZHURNAL.md, GATES_A/L7, cikly.md, vyhod/ishodnye|povtor|l7, zadaniya/*, l7_*, test_l7_*) — не мои (дирижёр и параллельный агент L7)

## ABANDON

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
