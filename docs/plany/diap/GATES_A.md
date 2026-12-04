# GATES_A — S5/S6, подход A до конца (блок Д-006), ветка gl3-v-diap, дирижёр, 04.12.2026

Команды — из корня копии `PhD_Vol_trading_gl3v_diap`. Гейты этапа 1 (`GATES.md`) не переписываются.

## A1 — шесть показателей × 2 стратегии и корреляция: напечатано / воспроизведено / отклонение / в пределах ±5 %
CHECK: python3 scripts/diap/l6_a_tablicy.py --check
EXPECT: OK; `tables/l6_svod.csv` — 13 строк на период, флаги заполнены
EVIDENCE: pending

## A2 — сделки в год и доля прибыльных: генератор и определение найдены, сверка со скриптом рисунка
CHECK: РУЧНОЙ — `tables/l6_opredeleniya.csv` и раздел в `L6_OTCHET.md` (строка `fig_4_1_4_2.py`, строка `stage5_msp.py`)
EXPECT: названо определение, дающее напечатанное, либо расчётное значение с пометкой о правке текста
EVIDENCE: pending

## A3 — ряд ставки
CHECK: git ls-tree -r --name-only gl3-v-trend -- docs/plany/trend/ | grep -i -c -E 'cbr|key_rate'
EXPECT: ≥ 1 — тогда пересчёт с файлом владельца; 0 — умолчание Д-006 записано, таблицы принимают `--stavka`
EVIDENCE: pending

## A4 — два периода: 2022–2025 и 2022 — 03.02.2026
CHECK: python3 scripts/diap/l6_a_tablicy.py --check
EXPECT: OK; в `l6_svod.csv` оба периода; дат после 03.02.2026 нет
EVIDENCE: pending

## A5 — таблица 17 тикеров × 2 стратегии с параметрами; Шарп по годам 2022–2025
CHECK: python3 -c "import pandas as pd; t=pd.read_csv('docs/plany/diap/tables/l6_po_tikeram.csv',comment='#'); g=pd.read_csv('docs/plany/diap/tables/l6_po_godam.csv',comment='#'); p=pd.read_csv('docs/plany/diap/tables/l6_parametry.csv',comment='#'); print(len(t),len(g),len(p))"
EXPECT: по тикерам 68 строк (17 × 2 × 2 периода); по годам ≥ 8; параметры — 17 × 2 × 5 лет = 170
EVIDENCE: pending

## A6 — справочные строки: равные веса; параметры только по годам до Y; отбор при 0,05 %; S5 без каждой бумаги
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --sverka
EXPECT: OK (V0 = эталон, max разность 0,0); `tables/l7_svod.csv` 16 строк; `tables/l6_spravochnye.csv` есть
EVIDENCE: pending

## A7 — тесты ветки
CHECK: python3 -m pytest tests/diap -q
EXPECT: passed, 0 failed (число тестов не меньше 58)
EVIDENCE: pending

## A8 — независимая проверка L6 и L7
CHECK: РУЧНОЙ — вердикт `docs/plany/diap/P4_VERDIKT.md`
EXPECT: подтверждено либо перечень расхождений, возвращённых авторам и исправленных
EVIDENCE: pending

## A9 — чужие файлы и отложенная выборка не тронуты
CHECK: git diff --name-only gl3-v...HEAD | grep -v -E '^(docs/plany/diap/|scripts/diap/|tests/diap/)' | wc -l
EXPECT: 0
EVIDENCE: pending

## ABANDON
—

## Реестр
закрыто 0 из 9; pending: 9.
