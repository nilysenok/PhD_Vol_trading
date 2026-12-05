# GATES — M5: сборщик отчёта владельцу по честному варианту, kodir, 05.12.2026

Файл составлен до начала работы; EVIDENCE заполнен по факту запуска (05.12.2026).

## G1 — сборка и самопроверка
CHECK: python3 scripts/diap/m_otchet.py && python3 scripts/diap/m_otchet.py --check
EXPECT: «записан …OTCHET_CHESTNYJ.md», затем «OK», код 0
EVIDENCE: «записан /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/docs/plany/diap/OTCHET_CHESTNYJ.md», затем «OK»; код 0

## G2 — в отчёте все 12 заголовков разделов (0…11)
CHECK: grep -c "^## [0-9]*\. " docs/plany/diap/OTCHET_CHESTNYJ.md
EXPECT: 12
EVIDENCE: 12

## G3 — 12 случайных чисел отчёта совпадают с таблицами
CHECK: python3 <scratchpad>/g3.py (12 случайных пар «вариант × показатель» из tables/m_krug1_varianty.csv, seed 5, найдены в строке своего варианта и стратегии отчёта)
EXPECT: 12 из 12
EVIDENCE: «12 из 12» (S6 № 11 просадка −8,79; S5 № 16 сделок в год 1,82; S6 № 23 доходность −5,88; S5 № 2 экспозиция 2,64; …)

## G4 — тесты сборщика: подмена ячейки меняет отчёт; ручная правка ловится
CHECK: python3 -m pytest tests/diap -q -k test_m_otchet
EXPECT: passed, 0 failed
EVIDENCE: 52 passed, 458 deselected. Мутации (в копии не делались — правка файла и возврат): «<» вместо «<=» в планке — 4 failed; «>» вместо «>=» в улучшении — 2 failed; пустой вариант не исключён — 10 failed; порог 17 входов «>» — 6 failed; `--check` всегда «OK» — 2 failed (ручная правка и смена таблицы). Код возвращён, 52 passed.

## G5 — три фразы M2_OTCHET.md исправлены
CHECK: grep -c "Все улучшения — движения\|оба почти ничего не торгуют\|при тех же 41 сделках" docs/plany/diap/M2_OTCHET.md
EXPECT: 0
EVIDENCE: 0 (строки 15, 51, 54 переписаны по таблице m_krug1_varianty.csv: из 17 улучшивших 7 торгуют больше базы, S5 № 05 — 41 вход при 40; пометка «исправлено 05.12 по замечанию аналитика»)

## G6 — в отчёте нет дат после 30.12.2025 в таблицах вариантов и нет чисел хвоста 2026
CHECK: grep -nE "2026-0[1-9]|2026-1|0[1-9]\.0[1-9]\.2026" docs/plany/diap/OTCHET_CHESTNYJ.md
EXPECT: пусто (кроме дословной цитаты правила из журнала)
EVIDENCE: одна строка — 149, дословная цитата п. 1 правила Д-008 («Данные 05.01–03.02.2026 в выборе вариантов не участвуют»); чисел хвоста и дат в таблицах вариантов нет

## G7 — из изменённого только файлы владения (свои)
CHECK: git status --short -uall
EXPECT: из моих — scripts/diap/m_otchet*.py, tests/diap/test_m_otchet*.py, OTCHET_CHESTNYJ.md, rychagi_vladelca.csv, M2_OTCHET.md, GATES_M5.md
EVIDENCE: мои — M2_OTCHET.md (M), GATES_M5.md, OTCHET_CHESTNYJ.md, rychagi_vladelca.csv, 9 файлов scripts/diap/m_otchet*.py, 3 файла tests/diap/test_m_otchet*.py; остальное (m_blok, m_vybor, m_validaciya, m_krug*, GATES_M3, K2_varianty.json и т. д.) — лист M3 другого кодера и изменения дирижёра (ZHURNAL, cikly, K2, задания)

## ABANDON

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
