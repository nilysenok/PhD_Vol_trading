# GATES — В11-H22R6: h22, круг 3 гипотез — концентрация потери по строкам (analitik, 05.12.2026 01:53)

Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Только dev (t⁺ ≤ 31.12.2021); обучений бустинга и pytest нет.

## G1 — карточек гипотез H22-32… не меньше четырёх, у каждой девять полей как у `gipotezy_h22_r3/H22-16.md`
CHECK: python3 docs/plany/lgbm/gipotezy_h22_r6/diag/check_r6.py cards
EXPECT: `cards: N ≥ 4, поля OK`
EVIDENCE: `cards: N = 6 ≥ 4, поля OK (H22-32 H22-33 H22-34 H22-35 H22-36 H22-37)`; rc=0 (05.12 02:12)

## G2 — диагностика одной командой воспроизводит все таблицы, база ENS.K первой строкой, t⁺ ≤ 31.12.2021
CHECK: python3 -W ignore docs/plany/lgbm/gipotezy_h22_r6/diag/diag_r6.py --check
EXPECT: первая строка `ENS.K М17 dev: файл 0.434424, пересчёт 0.434424 …`; строка `max t⁺ 2021-12-30` (или раньше); последняя `check: OK`
EVIDENCE: `ENS.K М17 dev: файл 0.434424, пересчёт 0.434424, max |Δ ln F| 0.0e+00; записано в задании 0.434424` / `max t⁺ 2021-12-30; max d 2021-11-30; строк 21097; …` / `check: OK`; rc=0 (05.12 02:11:10, повтор 02:12)

## G3 — чисел full нет: среди прочитанных файлов нет full / fwd / OTL / запрещённых каталогов; в документах листа нет ссылок на запрещённые файлы как на источник чисел
CHECK: python3 docs/plany/lgbm/gipotezy_h22_r6/diag/check_r6.py nofull
EXPECT: `nofull: OK`
EVIDENCE: `nofull: OK (входов 12, запрещённых 0, max t⁺ 2021-12-30, столбцов лет ≥ 2022: 0)`; rc=0

## G4 — ожидание в каждой карточке — число из таблиц диагностики (эффект к ENS.K совпадает с `diag/*.csv` до 0,01 п. п.)
CHECK: python3 docs/plany/lgbm/gipotezy_h22_r6/diag/check_r6.py expect
EXPECT: `expect: OK` (все карточки)
EVIDENCE: `expect: OK (H22-32 +0.000 ~ +0.000 ok; H22-33 -0.351 ~ -0.351 ok; H22-34 -0.322 ~ -0.322 ok; H22-35 -0.029 ~ -0.029 ok; H22-36 -0.160 ~ -0.160 ok; H22-37 -0.541 ~ -0.541 ok)`; rc=0

## G5 — кривая концентрации: доли М17 на 0,5 / 1 / 2 / 5 % худших строк и состав худших строк записаны таблицей
CHECK: python3 docs/plany/lgbm/gipotezy_h22_r6/diag/check_r6.py conc
EXPECT: `conc: OK` (4 доли, сумма долей всех строк = 1 с точностью 1e-9; состав по категориям на 1 % худших)
EVIDENCE: `conc: OK (0,5 / 1 / 2 / 5 %: 0.2043 / 0.2816 / 0.3660 / 0.4788; сумма вкладов 0.434424 = М17 0.434424; признаков состава 38)`; rc=0

## G6 — варианты и критерии записаны до счёта эффектов: `diag/PLAN_R6.md` старше таблиц гипотез
CHECK: python3 docs/plany/lgbm/gipotezy_h22_r6/diag/check_r6.py order
EXPECT: `order: OK`
EVIDENCE: `order: OK (PLAN_R6.md старше 5 таблиц гипотез)`; rc=0. Время файла плана 02:02:07, первый счёт 02:02:55; метка «02:04» в шапке плана ошибочна (своя ошибка, отчёт, строка 1).

## G7 — полный отчёт содержит обязательные разделы (своя ошибка, кривая, таблица гипотез, честная оценка, просмотренные строки, гейты, требует решения)
CHECK: python3 docs/plany/lgbm/gipotezy_h22_r6/diag/check_r6.py report
EXPECT: `report: OK`
EVIDENCE: `report: OK`; rc=0

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
