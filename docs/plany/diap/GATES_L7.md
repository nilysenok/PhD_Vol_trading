# GATES — L7 справочные варианты отбора параметров A (S5/S6), kodir, 04.12.2026

Задание: `docs/plany/diap/zadaniya/L7_A_spravochnye_otbory.md`. Команды — из корня копии `PhD_Vol_trading_gl3v_diap`.

## G1 — полный прогон четырёх вариантов
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --sverka --proverka-svoda (время — manifest.json, progon.log)
EXPECT: код 0; время записано
EVIDENCE: два полных прогона (4 процесса, load average ~35): 848 с и 770 с (vremya_vsego_s в манифесте = 769,8); оба напечатали «позиции: 147840 строк» и «OK»; parquet и csv побайтно равны между прогонами (SHA-256 47797723…, 9518967d…). Код возврата фонового запуска напрямую не наблюдался (nohup); те же проверки повторены без фона — rc=0 (G2, G4).

## G2 — V0 = эталон L4
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --sverka
EXPECT: последняя строка OK; строк с одной стороны 0; max |Δ позиции| 0,0
EVIDENCE: «строк V0 36960, эталон 36960, только с одной стороны 0, max |Δ позиции| 0.0, max |Δ доходности| 0.0»; OK; rc=0

## G3 — тесты: окно отбора, комиссия отбора, мутации
CHECK: python3 -m pytest tests/diap -q -k l7 -W ignore
EXPECT: passed, 0 failed
EVIDENCE: 8 passed, 80 deselected; весь tests/diap без интеграции: 87 passed, 1 deselected. Мутации в тесте: окно V1 включает год Y — ловится; комиссия отбора не подменилась — ловится

## G4 — l7_svod.csv: 16 строк; V0/П1 = l2_svod.csv
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --proverka-svoda
EXPECT: 16 строк; V0/П1 Шарп EW: S5 1,217, S6 2,059 совпадают с tables/l2_svod.csv; OK
EVIDENCE: «строк в l7_svod.csv: 16»; S5 EW 1,217 = 1,217; S5 W2 1,279 = 1,279; S6 EW 2,059 = 2,059; S6 W1 2,057 = 2,057; OK; rc=0

## G5 — дат после 03.02.2026 в выходе нет
CHECK: python3 -c (максимум date в pozicii_A_varianty.parquet)
EXPECT: <= 2026-02-03
EVIDENCE: 2026-02-03 00:00:00

## G6 — в git только файлы владения
CHECK: git status --short -uall (строки с l7 / GATES_L7 / L7_OTCHET)
EXPECT: только scripts/diap/l7_*.py, tests/diap/test_l7_otbory.py, docs/plany/diap/vyhod/l7/, tables/l7_*, L7_OTCHET.md, GATES_L7.md
EVIDENCE: l7-строки: scripts/diap/l7_ocenka.py, l7_otbory.py, l7_varianty.py; tests/diap/test_l7_otbory.py; vyhod/l7/{manifest.json, parametry_A_varianty.csv, pozicii_A_varianty.parquet, progon.log}; tables/l7_{parametry_sravnenie,po_godam,po_tikeram,svod}.csv; GATES_L7.md; L7_OTCHET.md. Остальное в статусе (l6_*, GATES_L6, GATES_A, cikly.md, ZHURNAL.md, vyhod/ishodnye, vyhod/povtor, zadaniya/) — чужое или до меня; файлы legacy_c22a4b3, l2_*, l3_* не менялись

## ABANDON
(нет)

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
