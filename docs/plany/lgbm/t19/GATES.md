# GATES — В9-T19, тест 2019 отдельным прогоном, kodir, 04.12.2026 (написан до счёта; время по `date`: 22:12 MSK)

## G1 — разведка записана до расчётного кода и счёта (файл с временем)
CHECK: `head -1 docs/plany/lgbm/t19/RAZVEDKA.md; ls -l --time-style=full-iso docs/plany/lgbm/t19/RAZVEDKA.md models_v2/gl3v/lgbm_t19/h1.py data/regen/gl3v_lgbm/t19/*.parquet | awk '{print $6,$7,$9}'` (mtime RAZVEDKA раньше mtime кода и рядов)
EXPECT: mtime RAZVEDKA.md < mtime первого ряда в `data/regen/gl3v_lgbm/t19/` и < mtime `h1.py`
EVIDENCE: `stat`: RAZVEDKA.md 22:05:06 < h1.py 22:11:05 < H1-5.VOL.t19.s42.parquet 22:15:50 (04.12.2026). ЗАКРЫТ.

## G2 — pytest листа зелёный (в том числе мутанты)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_t19.py -q`
EXPECT: N passed, 0 failed (мутанты: пара 2019 года в оценке слоя; остановка по 2019; K1p по 2019; (б) с t⁺ 2018 в обучении; строка > 2019-12-30 — отказ)
EVIDENCE: `python3 -m pytest tests/test_gl3v_lgbm_t19.py -q` → 20 passed (код 0), 23:06. Хук остановки гонял чужие `*_report.py` — красные из-за отсутствия data/ в копии (`tests/test_v2_de0_report.py FileNotFoundError`), не мои, не чинились. ЗАКРЫТ.

## G3 — известный ответ: размороженный протокол тем же кодом воспроизводит общий (dev) ряд на строках 2019 побитно
CHECK: `python3 -m models_v2.gl3v.lgbm_t19 report` (раздел «известный ответ»: max |Δ ln F| по версиям)
EXPECT: h1 VOL / OBA (а): цепочка, TR, ансамбль = 0; h5 GF175 сырой прогноз = 0, КЛ1 размороженная = ряд общего конвейера; h22 F3, MON, ENS, ENSK1 = 0; печатный ряд 0,2898 / 0,3815 / 0,4551 — другая конфигурация (Optuna, `diss`), воспроизведение не требуется (задание, п. 3), объяснено звеньями
EVIDENCE: `report` rc 0, `T19_CHECKS.csv`: 14 проверок, все max |Δ ln F| = 0.0 (h1 VOL/OBA цепочка, TR+K1p, ансамбль; h5 сырой прогноз по трём зёрнам, 12 801 строка; h22 F3 и MON заново обученного шага 2019 против dev-ряда, 12 512 строк; ENS и ENSK1 размороженные против dev-рядов). Печатные 0,2898/0,3815/0,4551 не воспроизводились (другая конфигурация, RAZVEDKA п. 1). ЗАКРЫТ.

## G4 — ни одной строки с датой > 2019-12-30 не прочитано
CHECK: `python3 -m models_v2.gl3v.lgbm_t19 report` (раздел «чтения»: max date по журналу READS.jsonl и по рядам `data/regen/gl3v_lgbm/t19/`)
EXPECT: max date ≤ 2019-12-30 во всех журналах и рядах; тест отказа (G2) на строку 2019-12-31 проходит
EVIDENCE: строка `G4` в `T19_CHECKS.csv`: n = 69 записей журнала чтений, нарушений 0, max date рядов 2019-12-27; отказ на 2019-12-31 — тесты `test_check_max_refuses_late_row`, `test_read_dated_predicate_and_refusal`. Оговорка: опорные dev-ряды читались с предикатом по дате строки, поэтому в память попали значения `rv` строк декабря 2019 (цель — январь 2020); в оценку отдельного прогона они не входят. ЗАКРЫТ.

## G5 — таблица T19.md / T19.csv: версия, h, тест 2019 (отдельный прогон; для h1 — (а) и (б)), строки 2019 общего ряда (справочно), цель, к цели %, планка (+5 % / +2 % / цель), по бумагам
CHECK: `python3 -m models_v2.gl3v.lgbm_t19 report && test -s docs/plany/lgbm/t19/T19.csv && head -3 docs/plany/lgbm/t19/T19.csv`
EXPECT: строки H1-5.VOL (а, б), H1-5.OBA (а, б), UPR8.LG5.GF175, H22-11.ENS, H22-18.ENSK1; столбцы по заданию; файл по бумагам рядом
EVIDENCE: `report` rc 0; `T19.csv` 7 строк (VOL а/б, OBA а/б, GF175, ENS, ENSK1), `T19_BY_TICKER.csv` 119 строк + шапка, `T19.md`. ЗАКРЫТ.

## G6 — пакеты ворот, слоёв и версий не правлены; запись только во владение
CHECK: `git status --short | grep -v "lgbm_t19\|test_gl3v_lgbm_t19\|docs/plany/lgbm/t19\|data/regen/gl3v_lgbm/t19"` (чужие изменения — не мои: `lgbm_itog`, `lgbm_srav`, `gipotezy_h22_r4`)
EXPECT: в моём владении только перечисленные пути; в `lgbm_h1*`, `lgbm_h22*`, `upr8`, `t3*`, `kal` изменений нет (`git diff --stat -- models_v2/gl3v/lgbm_h1a …` пусто)
EVIDENCE: `git diff --stat` по lgbm_h1a/b/f, lgbm_h22a/c/g/k, upr8, t3, kal — пусто; вне моего владения в `git status` только чужое (`docs/plany/lgbm/kalendar/`, `tests/test_gl3v_lgbm_vorota_sha.py`, `lgbm_itog`, `lgbm_srav`, `gipotezy_h22_r4`). ЗАКРЫТ.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(нет)

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0 (отступления и вопросы — в `OTCHET_V9_T19.md`)
