# GATES — раздел A-LG линии 2 (LightGBM h1 и h22, гипотезы точности), аналитик, 03.12.2026

Задание: `docs/zadaniya/2026-12-03_gl3v_liniya2.md`, «Общая часть» и раздел «A-LG». Выход: `docs/plany/lgb_gipotezy/GIPOTEZY.md`. Команды — из корня копии `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`.

## G1 — история LightGBM h1 восстановлена: принятые и отклонённые ступени с числами и причинами
CHECK: grep -c "RG4\|TRG22\|T3c10.TR\|G1g\|H1-A\|P1 \|W1 \|LT1\|F23" docs/plany/lgb_gipotezy/GIPOTEZY.md
EXPECT: ≥ 9 строк
EVIDENCE: pending

## G2 — история LightGBM h22 восстановлена: принятые и отклонённые ступени с числами и причинами
CHECK: grep -c "NOES\|MON\|T22\|AG \|LV \|Y1 \|K22\|F22\|QO" docs/plany/lgb_gipotezy/GIPOTEZY.md
EXPECT: ≥ 9 строк
EVIDENCE: pending

## G3 — названо, почему L8 не принят
CHECK: grep -c "L8" docs/plany/lgb_gipotezy/GIPOTEZY.md
EXPECT: ≥ 3 строк, среди них причина отказа по (43)
EVIDENCE: pending

## G4 — разобраны ранняя остановка и 400 деревьев на h22
CHECK: grep -c "T400\|ранн" docs/plany/lgb_gipotezy/GIPOTEZY.md
EXPECT: ≥ 3 строк
EVIDENCE: pending

## G5 — разбор ошибок по годам и бумагам для обеих конфигураций
CHECK: grep -c "MTLR\|SBER\|2022" docs/plany/lgb_gipotezy/GIPOTEZY.md
EXPECT: ≥ 6 строк
EVIDENCE: pending

## G6 — по каждой конфигурации: не больше трёх гипотез со всеми полями либо заключение об исчерпании
CHECK: grep -c "^### Гипотеза\|^## .*исчерпан\|Заключение об исчерпании" docs/plany/lgb_gipotezy/GIPOTEZY.md
EXPECT: гипотез ≤ 3 на конфигурацию; у конфигурации без гипотез — заключение
EVIDENCE: pending

## G7 — порог различимости назван значением и источником; ожидаемый эффект сопоставлен с ним
CHECK: grep -c "MOSHCHNOST" docs/plany/lgb_gipotezy/GIPOTEZY.md
EXPECT: ≥ 2 строк
EVIDENCE: pending

## G8 — L8 и механическое сокращение деревьев не предложены повторно
CHECK: РУЧНОЙ — смысл текста командой не проверяется; чтение разд. 2.5, 3.4 и разд. 4, 5 документа
EXPECT: среди гипотез нет L8, потолков деревьев и ES
EVIDENCE: pending

## G9 — каждое число имеет путь источника; не менее 8 чисел сверено командой с первичным файлом
CHECK: набор grep по первичным файлам (перечень — в EVIDENCE)
EXPECT: каждое из ≥ 8 чисел найдено в названном файле
EVIDENCE: pending

## G10 — расчёты не запускались; код, тесты, файлы выпуска и git не тронуты
CHECK: РУЧНОЙ — перечень выполненных команд: только чтение (grep, sed, cat, ls, awk, python3 для разбора json); find docs/plany/lgb_gipotezy -type f
EXPECT: записаны только GIPOTEZY.md и GATES.md
EVIDENCE: pending

## G11 — запрещённое не открывалось (`data/`, `test_locked/`, `.env`, `fwd`, `OTL`, `PROTOKOL_OTLOZH.md`)
CHECK: РУЧНОЙ — перечень прочитанных путей
EXPECT: запрещённых путей среди прочитанных нет; случайно увиденное раскрыто
EVIDENCE: pending

## G12 — одно определение метрики, окно и выпуск у чисел; нет предложений по гибриду
CHECK: grep -c "М17" docs/plany/lgb_gipotezy/GIPOTEZY.md; РУЧНОЙ — чтение разд. 0 и 4
EXPECT: метрика объявлена в шапке; предложений по гибриду нет
EVIDENCE: pending

## Реестр
закрыто 0 из 12; ABANDON: 0; pending: 12
