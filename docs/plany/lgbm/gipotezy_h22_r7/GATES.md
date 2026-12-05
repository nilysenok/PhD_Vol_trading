# GATES — лист В15-H22T (LightGBM h22: обучение по каждому тикеру отдельно), kodir, 05.12.2026

Основа: `.claude/rules/polnota.md`, шаблон `templates/GATES.md`. Только dev (t⁺ ≤ 31.12.2021). Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; `M = python3 -W ignore -m models_v2.gl3v.lgbm_h22t`. Заполнено 05.12.2026 11:33 MSK.

## G1 — карточки H22-40…42, PORYADOK.md и REGISTR.md записаны до первого обучения; sha совпадают; время регистрации раньше записи любого ряда
CHECK: M --check-cards
EXPECT: «cards: OK»
EVIDENCE: «cards: OK», rc 0. Регистрация 2026-12-05 11:13:49 MSK; первый сохранённый ряд (F3x s42 y2017) 11:19:12.

## G2 — первая строка счёта: база ENS.K воспроизведена (М17 dev 0,434424, допуск 5·10⁻⁷) и побитно равна сохранённому dev-ряду `H22-11.ENS.K`
CHECK: M --data-root $R --base
EXPECT: «base: DONE», М17 0,434424, max |Δ ln F| = 0,0
EVIDENCE: «base: ENS.K М17 dev 0.434424 (известный 0.434424), max |Δ ln F| к сохранённому dev-ряду 0.0, побитно True, к слоям листа 0.0, строк 21097 / base: DONE», rc 0.

## G3 — известный ответ обучения: свой общий шаг F3 (без исключения) воспроизводит сохранённый NOES побитно (зерно 42, годы 2017 и 2021); шаг MON (M22) 2017 — побитно
CHECK: M --data-root $R --known
EXPECT: «known: DONE», max |Δ ln F| = 0,0 у трёх шагов
EVIDENCE: F3 s42 2017, 2021 и MON s42 2017: строк 4284 / 3961 / 4284, max |Δ ln F| = 0.0, ключи совпали, побитно True; «known: DONE».

## G4 — правило IRAO: 23 пары h22 из PARY.csv (sha записан) исключены из обучения всех моделей листа, строки оценки не изменены; тест на синтетике с мутантами
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h22t.py -q -k "irao or defect"
EXPECT: passed, 0 failed
EVIDENCE: «4 passed, 14 deselected». Плюс на данных: `--audit` — 23 пары в обучающем наборе каждого шага F3x / MONx (G9).

## G5 — строка «база с исключением задетых пар»: F3x и MONx (15 + 15 обучений) готовы, М17 ENSx.K посчитан отдельно от рычага
CHECK: M --data-root $R --status
EXPECT: F3x 15/15, MONx 15/15
EVIDENCE: F3x models_done 15/15, MONx 15/15 (stale 0). М17 ENSx под слоями 0,484488, эффект к ENS.K −11,52 % (`H22T_DEV.csv`, строка «база|ENSx»).

## G6 — обучения карточек H22-40 / 41 / 42 (по 255 малых моделей) готовы
CHECK: M --data-root $R --status
EXPECT: H40 255/255, H41 255/255, H42 255/255
EVIDENCE: H40 255/255, H41 255/255, H42 255/255 (stale 0; wall_s 39,0 / 20,3 / 56,5).

## G7 — таблицы листа записаны и воспроизводятся (`--check` ничего не пишет)
CHECK: M --data-root $R --check
EXPECT: «check: OK»
EVIDENCE: «check: OK» (повтор после записи отчёта; md5 `H22T_DEV.csv` до и после совпал).

## G8 — тесты листа с мутантами и тест sha ворот
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h22t.py tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: passed, 0 failed
EVIDENCE: «34 passed» (18 листа + 16 sha ворот).

## G9 — PIT и dev-граница по метаданным всех шагов, вложение init
CHECK: M --data-root $R --audit
EXPECT: «audit: OK»
EVIDENCE: «audit: OK».

## G10 — существующие пакеты, их тесты и VOROTA.csv не изменены; правки только в своих путях
CHECK: git status --short | sort | diff - <снимок до листа> | grep '^<' | grep -v '??' | wc -l; git diff --stat | tail -1
EXPECT: 0 новых изменений отслеживаемых файлов; новые пути — только свои
EVIDENCE: 0; `git diff --stat` пусто. Новые неотслеживаемые пути моего листа: `models_v2/gl3v/lgbm_h22t/`, `tests/test_gl3v_lgbm_h22t.py`, `docs/plany/lgbm/gipotezy_h22_r7/`; `data/regen/gl3v_lgbm/h22t/` — под ignore. Прочие `??` — других листов.

## G11 — отчёт OTCHET_V15_H22T.md: числа из таблиц листа
CHECK: M --data-root $R --check + сверка чисел отчёта с `H22T_DEV.csv`, `H22T_META.csv`, `diag_t --eval`
EXPECT: «check: OK»; расхождений нет
EVIDENCE: «check: OK»; числа отчёта перенесены из `H22T_DEV.md`, `H22T_META.csv` и вывода `diag_t --eval` (ручная сверка по таблицам выполнена).

## ABANDON
ABANDON: K1 — эффект версии с сигналом K1 не считался: ни одна ступень не принята по R2 (по условию листа считается только у принятой), дивидендные данные не использовались.

## Реестр
закрыто 11 из 11; ABANDON: 1 (K1 — не применимо: нет принятой ступени); pending: 0
