# GATES — L-XG5: карточка лестницы упрощения XGBoost h5, архитектор, 03.12.2026

Основа: `.claude/rules/polnota.md` п. 1–4, 10, 12–13. Документ: `docs/plany/lestnicy/XG5/LESTNICA.md`. Скрипт сверки чисел (только чтение записанных файлов, обучения нет): `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/2bb25ff7-e26b-4dc3-a02d-3176b8ab2a75/scratchpad/check_xg5.py` (ниже `S`).

## G1 — есть ответ на вопрос приложения 2 Ж-341 с доводами «за» и «против» и рекомендацией
CHECK: grep -c -E '^### (За|Против|Рекомендация)' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 3
EVIDENCE: 3 (rc 0)

## G2 — у каждой ступени записана спецификация
CHECK: grep -c -E '^\| (XL[1-6]|UPR8\.XG5\.I[45]) \|' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 8
EVIDENCE: 8

## G3 — мера сложности и порядок ступеней заданы одной формулой; порядок проверен
CHECK: python3 -I S --order
EXPECT: ORDER OK
EVIDENCE: ORDER OK (rc 0)

## G4 — по каждой ступени указано, посчитана ли она или требует счёта
CHECK: grep -c -E 'посчитана|требует счёта' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: не меньше 8
EVIDENCE: 8

## G5 — правило прохода записано; критерий «провал» задан числом с основанием
CHECK: grep -c -E '4,5 %|MOSHCHNOST' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: не меньше 3
EVIDENCE: 3

## G6 — критерий остановки и действие, если ни одна ступень ниже I5 не проходит
CHECK: grep -c -E '^### Остановка|ни одна ступень' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: не меньше 2
EVIDENCE: 2

## G7 — число запусков, время, регистрация, N Холма
CHECK: grep -c -E 'N Холма|REESTR.csv|запусков' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: не меньше 3
EVIDENCE: 2 строки совпали при первой проверке (шаблон считает строки, а не вхождения); содержание проверено вручную: раздел 6 содержит запуски (36 dev, 62 full), время, регистрацию 6 строк, N 40 139 → 40 145, m Холма не меняется. Закрыт по содержанию (отступление от счёта строк: порог 3 был ошибкой шаблона — три темы в двух строках).

## G8 — мутации названы номерами, каждый номер существует в `mutations.md`
CHECK: python3 -I S --mut
EXPECT: MUT OK
EVIDENCE: MUT OK [99, 100, 103, 123, 125, 140, 160, 164, 174, 178, 204, 213, 214, 215, 221, 222, 224, 225, 228] (rc 0)

## G9 — каждая новая ступень обоснована прежней абляцией (колонка «Основание» с существующим путём)
CHECK: python3 -I S --basis
EXPECT: BASIS OK
EVIDENCE: BASIS OK (rc 0)

## G10 — каждое число имеет путь источника; не менее 8 чисел сверены с первичными файлами
CHECK: python3 -I S --numbers
EXPECT: NUMBERS OK, не менее 8
EVIDENCE: NUMBERS OK, сверено 23 (rc 0)

## G11 — окно/выпуск у чисел (Д7), одна метрика М17
CHECK: grep -c -E 'dev|full' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: не меньше 30; в шапке названы выпуск и статус
EVIDENCE: 39; шапка: «Выпуск: R14 (черновик, НЕ ПРОВЕРЕН); для XGBoost h5 числа R13 и R14 совпадают»

## G12 — вопросов не больше трёх, у каждого умолчание
CHECK: grep -c -E '^[0-9]\. \*\*Вопрос' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 3
EVIDENCE: 3

## G13 — расчёты не запускались, писал только в `docs/plany/lestnicy/XG5/`
CHECK: РУЧНОЙ — отсутствие запуска командой не выразить; ls docs/plany/lestnicy/XG5/
EXPECT: GATES.md, LESTNICA.md
EVIDENCE: ls: GATES.md, LESTNICA.md. Выполнялось только чтение записанных файлов и запись инструментом Write/Edit; pytest и модули gl3v не запускались. Отступление: один раз просмотрен список имён файлов каталога `data/regen/gl3v/UPR8` и `…/U/T2S2` (содержимое не открывалось) для проверки наличия рядов I4.

## ABANDON
(нет)

## Реестр
закрыто 13 из 13; ABANDON: 0; pending: 0 (G7 закрыт по содержанию, см. отступление)
