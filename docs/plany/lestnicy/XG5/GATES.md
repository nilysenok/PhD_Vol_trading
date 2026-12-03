# GATES — L-XG5: карточка лестницы упрощения XGBoost h5, доработка после проверки 03.12.2026

Основа: `.claude/rules/polnota.md` п. 1–4, 10, 12–13. Документ: `docs/plany/lestnicy/XG5/LESTNICA.md`. Корень CHECK — `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Скрипт сверки (только чтение отчётных файлов `docs/otchety/gl3v`, `docs/plany`, `.claude/rules/mutations.md`; обучения нет): `docs/plany/lestnicy/XG5/scripts/check_xg5.py` (ниже `S`). Прежний скрипт во временном каталоге исчез; все гейты перезапущены 03.12.2026 (EVIDENCE — фактический вывод этого запуска).

## G1 — есть ответ на вопрос приложения 2 Ж-341 с доводами «за», «против» и рекомендацией
CHECK: grep -c -E '^### (За|Против|Рекомендация)' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 3
EVIDENCE: 3

## G2 — у каждой ступени записана спецификация (XL1–XL6, I4, I5)
CHECK: grep -c -E '^\| (XL[1-6]|UPR8\.XG5\.I[45]) \|' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 8
EVIDENCE: 8

## G3 — мера сложности (n, L, E, период, κ) и порядок ступеней заданы одной формулой; порядок в тексте равен вычисленному
CHECK: python3 -I S --order
EXPECT: ORDER OK
EVIDENCE: ORDER OK XL3·К0 < XL3·К1 < XL4·К0 < XL4·К1 < XL5·К0 < XL5·К1 < XL6·К0 < XL6·К1 < I4·К0 < I4·К1 < I5·К0 < I5·К1 (rc 0)

## G4 — мера названа словами владельца (Ж-341, прил. 2, п. 1) в его порядке, отступления записаны отдельной строкой
CHECK: grep -c -E 'число компонент, параметров, оценок, частота переоценки|Отступления от слов владельца' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 2
EVIDENCE: 2

## G5 — по каждой ступени указано, посчитана ли она или требует счёта
CHECK: grep -c -E 'посчитана|требует счёта' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: не меньше 8
EVIDENCE: 8

## G6 — критерий выбора ступени дан тремя вариантами В1, В2, В3 с последствиями по записанным числам; подобранного порога в роли правила нет; умолчание В1
CHECK: sed -n '/^### Варианты критерия/,/^### Остановка/p' docs/plany/lestnicy/XG5/LESTNICA.md | grep -c -E '^\*\*В[123] '
EXPECT: 3
EVIDENCE: 3
CHECK-2: python3 -I S --stab
EXPECT-2: STAB OK (таблица потерь по годам, бумагам, кризису сходится с `UPR8/decisions_XG5.json`; В2 и В3 посчитаны по записанным числам)
EVIDENCE-2: STAB OK (rc 0): I6 / I5 / I4 / G200 против точной — бумаг ≤ 1,0: 14 / 11 / 11 / 13, лет ≤ 1,0: 4 / 4 / 3 / 4; В2 против D1: I6 да, I5 нет, I4 нет, G200 нет; В3: I6, I5, I4 да, G200 нет

## G7 — критерий остановки и действие, если ни одна ступень ниже I5 не проходит
CHECK: grep -c -E '^### Остановка|ни одна ступень' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: не меньше 2
EVIDENCE: 3

## G8 — число обучений, время, регистрация, N программы пересчитаны от `REESTR.csv` и `L0/N_PRIOR.csv`
CHECK: python3 -I S --n
EXPECT: N OK (в тексте 40 140 и 40 154)
EVIDENCE: N 3459 36681 40140 -> 40154; N OK (rc 0)

## G9 — мутации названы номерами, каждый номер существует в `mutations.md`
CHECK: python3 -I S --mut
EXPECT: MUT OK (не меньше 10 номеров)
EVIDENCE: MUT OK [99, 100, 103, 123, 125, 140, 160, 164, 174, 178, 204, 213, 214, 215, 221, 222, 224, 225, 228] (rc 0)

## G10 — каждая ступень обоснована путём первичного файла (колонка «Основание» с существующим путём)
CHECK: python3 -I S --basis
EXPECT: BASIS OK, 8 строк
EVIDENCE: BASIS OK 8 строк (rc 0)

## G11 — каждое число имеет путь источника; не менее 8 чисел сверены с первичными файлами
CHECK: python3 -I S --numbers
EXPECT: NUMBERS OK, не менее 8
EVIDENCE: NUMBERS OK, сверено 33 (rc 0): цель и порог, D1 и I5 dev/full, КЛ0 I5 и I4, потеря и p90 I5 и I4 против точной, максимумы по бумагам и годам, кризис, MDE(0,5), MDE(0,8), дат в паре, MDE LightGBM, G100, F4, T200, R2, K2, C1 в `UPR11.md`, p Холма точной и рекомендованной

## G12 — окно и выпуск у чисел (Д7), одна метрика М17; в шапке названы выпуск и статус
CHECK: grep -c 'Выпуск: R14 (черновик, НЕ ПРОВЕРЕН)' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 1 (и шапка «план до счёта, без расчётов»)
EVIDENCE: 1; в шапке: «Статус: план до счёта, без расчётов; ждёт одобрения владельца»; строк со словами dev или full: 53

## G13 — каждое замечание проверки (раздел 3 `VERIFY_VOLNA1.md`, 10 замечаний) и раздел 0 закрыты или оспорены в разделе «Изменения после проверки 03.12»
CHECK: sed -n '/^## Изменения после проверки 03.12/,/^## 0\./p' docs/plany/lestnicy/XG5/LESTNICA.md | grep -c -E '^[0-9]+\. \((зам\. [0-9]+|D-L п\. [0-9])'
EXPECT: 13 (замечания 1–10, D-L п. 2, 3, 4; замечание 1 одновременно закрывает раздел 0)
EVIDENCE: 13

## G14 — вопросов не больше трёх, у каждого умолчание
CHECK: sed -n '/^## 8/,$p' docs/plany/lestnicy/XG5/LESTNICA.md | grep '^[0-9]\. \*\*Вопрос' | grep -c -i 'умолчан'
EXPECT: 3
EVIDENCE: 3

## G15 — условия «переоценка не реже раза в два года» и «компонента скачков сохранена» проверены на каждой ступени; нарушающие вынесены в контроль
CHECK: grep -c -E '\*\*контроль\*\* \(нет скачка\)' docs/plany/lestnicy/XG5/LESTNICA.md
EXPECT: 2 (XL1, XL2); раздел «Проверка условий Ж-341 на каждой ступени» присутствует
EVIDENCE: 2; раздел присутствует (grep -c 'Проверка условий Ж-341 на каждой ступени' → 1)

## G16 — расчёты не запускались; писал только в `docs/plany/lestnicy/XG5/`; каталог `data/` и выборка 2026 не открывались
CHECK: ls docs/plany/lestnicy/XG5/ docs/plany/lestnicy/XG5/scripts && grep -c -E 'ROOT / "data|OT.*data/|data/regen' docs/plany/lestnicy/XG5/scripts/check_xg5.py
EXPECT: GATES.md, LESTNICA.md, scripts; scripts/check_xg5.py; далее 0 (скрипт не обращается к `data/`)
EVIDENCE: «GATES.md LESTNICA.md scripts» и «check_xg5.py»; grep → 0. Из команд использованы только чтение файлов `docs/` и запуск `check_xg5.py` (чтение); обучение, pytest, git, `--write/--register`, чтение `data/`, `fwd`, `OTL` не выполнялись. Часть «не открывались» командой не доказывается — ручной гейт, подтверждено протоколом сессии.

## ABANDON
(нет)

## Реестр
закрыто 16 из 16; ABANDON: 0; pending: 0. Отступления: G16 — ручная часть (отсутствие действий командой не выразить); прежние отступления G7 и G13 сняты (G7 закрыт по совпадению с EXPECT, G13 заменён гейтом G16 без обращения к `data/`).
