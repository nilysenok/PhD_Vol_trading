# GATES — В7-H22K (слой дивидендного гэпа K1: dev и инструмент ворот), kodir, 04.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`, `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. sha замыкания кода: f39c10fcb2ddad76372145707e3b3c8d7daa54e8b887ab39c90c160055b70e44.

## G1 — `--check` (dev) для обоих кандидатов: rc 0, ничего не пишет
CHECK: python3 -m models_v2.gl3v.lgbm_h22k --cand H22-18.ENSK1 --check; python3 -m models_v2.gl3v.lgbm_h22k --cand H22-16.S4K1 --check
EXPECT: «check(dev): OK», rc 0 у обоих
EVIDENCE: «check(dev): OK», rc 0 у обоих (после `--dev`; «не пишет» — тест test_check_dev_ok_reads_only_and_catches_tampering, снимок дерева до/после равен)

## G2 — pytest зелёный, мутанты пойманы
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h22k*.py -q
EXPECT: все тесты passed; мутанты (объявление ≤ d, дата цели из панели, P_d дня d+1, «только агрегаторы», DPS без множителя VTBR, контроль со сдвигом 0, замок после чтения, фильтр дат, слой видит будущее, проверка t4c5 на границе окна) пойманы
EVIDENCE: layer 15 passed (7,6 с); gate 46 passed (два кандидата), итого 61 passed; мутанты — в тестах `caught(...)` / «MUTANT-CAUGHT»

## G3 — таблица ступеней dev с вердиктами (K1 над S4; K1 над ансамблем; H22-17)
CHECK: python3 -m models_v2.gl3v.lgbm_h22k --dev --data-root $R; затем чтение docs/plany/lgbm/rezultat/H22K/DEV_STUPENI.csv
EXPECT: файл есть, у каждой ступени вердикт по условиям (а)–(д), контролям и знаку без дат цели 2020-02…04
EVIDENCE: H22-16.S4K1 +4,567 % принята; H22-18.ENSK1 +5,081 % принята; H22-17 +0,209 % нет (`DEV_STUPENI.csv`, `DEV_KONTROLI.csv`, `OTCHET_V7_H22K.md`)

## G4 — максимум t⁺ ≤ 2021-12-30; строк свода и баров после 2021 не прочитано
CHECK: тесты фильтра дат свода / сверки / баров + строки «max t⁺» и «строк свода с реестром ≥ 2022-01-01» в DEV_SVERKA.csv
EXPECT: max t⁺ ≤ 2021-12-30; число прочитанных строк свода с реестром ≥ 2022-01-01 равно 0
EVIDENCE: max t⁺ 2021-12-30; max d 2021-11-30; строк свода ≥ 2022-01-01: 0 (предикат на потоковом чтении); последний бар 2021-12-30 23:40; тест test_svod_sverka_bars_filters_… passed (мутант без фильтра ловится)

## G5 — `--dev-equal` обоих кандидатов: max |Δ ln F| = 0, отметка записана
CHECK: python3 -m models_v2.gl3v.lgbm_h22k --cand <К> --dev-equal --data-root $R
EXPECT: max |Δ ln F| = 0.0; «отметка записана»
EVIDENCE: H22-18.ENSK1: max |Δ ln F| = 0.0, rc 0, отметка записана; H22-16.S4K1: 0.0, rc 0, отметка записана; sha кода выше

## G6 — отказ `--gate` без строки разрешения: до чтения данных, без записей
CHECK: python3 -m models_v2.gl3v.lgbm_h22k --cand <К> --gate --data-root $R (в VOROTA.csv строки нет)
EXPECT: «отказ --gate (данные не читались, ничего не записано)», rc 3; нет замка, ряда full, результата
EVIDENCE: оба кандидата rc 3, «нет строки … в VOROTA.csv» (S4K1 ещё «нет сохранённого ряда базы H22-10.S4.full.h22.parquet»); `ls data/regen/gl3v_lgbm/h22k` — замка и ряда full нет

## G7 — DOPOLNENIE.md: правило отбора событий, единицы, остановка торгов 2022
CHECK: наличие и содержание docs/plany/lgbm/vorota/H22-18.ENSK1/DOPOLNENIE.md и H22-16.S4K1/DOPOLNENIE.md (у каждого звена файл:строка)
EXPECT: файлы есть, звенья перечислены с файлом и строкой
EVIDENCE: оба файла записаны; раздел 4 — дата цели по календарю против фактической, остановка торгов 2022 (поведение по коду, реальные данные 2022 не читались)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
