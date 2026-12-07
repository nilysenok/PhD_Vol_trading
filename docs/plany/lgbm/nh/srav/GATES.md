# GATES — В33-SRAV, kodir, 07.12.2026 (написано 20:38 по `date`, до первой правки; доказательства — 20:44–20:48)

Определение DM — одно, импортом из `lgbm_srav.calc.window_row` → `stat.core.dm_m17` (ряд D_t по М17, Ньюи–Уэст–Бартлетт, лаг h−1+⌈4(T/100)^(2/9)⌉, поправка HLN, t Стьюдента T−1, p двустороннее). Знак: плюс — LightGBM лучше.

## G1 — ряды прочитаны после sha256; даты ≤ 2026-02-03
CHECK: python3 -m models_v2.gl3v.lgbm_nhsr --check; python3 -m pytest tests/test_gl3v_lgbm_nhsr.py -q -k date
EXPECT: sha HAR-J (из записки) и прежних версий (из VERSII.csv) сверены до чтения; max дата ≤ 2026-02-03; тест отказа passed
EVIDENCE: --check: «OK: М17 16 рядов равны записанным (≤ 5e-7); ширина ≤ 58; sha проверены до чтения», rc=0 (sha — в `series.read` до чтения, несовпадение — SravError, тест `test_date_limit_predicate_and_guard` passed; предикат date ≤ 03.02.2026 при чтении, вторая страховка — отказ); макс. дата рядов 2025-12-30. sha всех входов — `data/regen/gl3v_lgbm/nh/srav/VHODY.csv`

## G2 — М17 каждого ряда на своих строках равен записанному (6 знаков)
CHECK: python3 -m models_v2.gl3v.lgbm_nhsr --check; python3 -m pytest tests/test_gl3v_lgbm_nhsr.py -q -k gates
EXPECT: ок во всех строках (новые, прежние, HAR-J, тест 2019)
EVIDENCE: 16 рядов, ok во всех (SRAV_SVERKA.csv: 0,359757 / 0,625507 / 0,848841 / 0,823033; прежние 0,360250 / 0,620229 / 0,863762 / 0,839556; HAR-J 0,482459 / 0,729579 / 0,901400; т2019 0,371057 / 0,415257 / 0,396870; HAR-J т2019 0,407206 / 0,462513); тесты `-k gates` passed (в полном прогоне «15 passed in 6.54s»)

## G3 — одни и те же строки: пересечение ключей, факт RV ≤ 1e-9, строки вне пересечения показаны
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhsr.py -q -k "intersect or mutant"; cat docs/plany/lgbm/nh/srav/SRAV_SVERKA.csv
EXPECT: мутант «несовпадающие строки» ловится; в сверке строки вне пересечения по каждой паре
EVIDENCE: мутант nointersect (подмена `calc.srav.cut` без отбора по ключам) — `test_intersection_and_mutant_unequal_rows_caught` failed на мутанте, passed на правке; SRAV_SVERKA.csv: вне пересечения 0 у всех 16 рядов (39 488 строк на ряд full, 4 284 в тесте 2019), max |Δrv| = 0, расхождений даты цели с HAR-J 0

## G4 — таблицы SRAV.md / SRAV.csv: версия против HAR-J, прежние против HAR-J, новая против прежней; full и без 2022; чтение А и Б
CHECK: python3 -m models_v2.gl3v.lgbm_nhsr --write; python3 -m models_v2.gl3v.lgbm_nhsr --check; python3 -c "максимум len строки SRAV.md" (в знаках; awk считает байты — для кириллицы не годится)
EXPECT: write/check rc 0; максимальная ширина строки ≤ 60 знаков
EVIDENCE: write rc 0 («SRAV.csv 51 строк»); check rc 0; максимум 58 знаков (272 строки); 51 строка = 3 группы × 4 варианта × 2 окна × 2 чтения (48) + 3 теста 2019

## G5 — тест 2019: h5 `N+O`, h22 `P` (б/с и с/с) против T2019 HAR-J; h1 `PO`/`P` — «нет ряда», пока файла нет; повторный запуск подхватывает файл
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhsr.py -q -k "t2019 or pickup"
EXPECT: passed; строка h1 в SRAV.md — «нет ряда»
EVIDENCE: passed (`test_h1_t19_pickup`, `test_t2019_rows_and_render_width`, `test_t2019_h1_present_is_compared_when_file_exists`); в SRAV.md строки «h1 PO | нет ряда», «h1 P | нет ряда»; ожидаемый файл — `data/regen/gl3v_lgbm/nh/ryady/*T2019*h1*.parquet` (без POTERI/ZERNA в имени), столбцы date, ticker, rv, f, versiya (PO | P); на момент прогона каталога `nh/ryady/` нет

## G6 — по годам 2017–2025 на горизонт: узкая таблица
CHECK: grep -c "^## По годам" docs/plany/lgbm/nh/srav/SRAV.md
EXPECT: 3 (h1, h5, h22)
EVIDENCE: 3

## G7 — тесты: DM на синтетике (равные → 0; известный сдвиг), исключение 2022 убирает только 2022, мутант, числа = воротам
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhsr.py -q; мутанты (плагин в каталоге сессии): nointersect, sign, win2021, readingB, nopredicate, tolerance
EXPECT: 15 passed; каждый мутант — failed
EVIDENCE: «15 passed in 6.54s»; мутанты: nointersect — 1 failed; sign — 4 failed (известный сдвиг, независимый DM ×3); win2021 — 1 failed (исключение 2022); readingB — failed/errors (чтение Б); nopredicate — 1 failed (предел дат); tolerance — 2 failed (числа = воротам)

## G8 — границы работы: охрана ворот, py_compile, запись только во владение
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q; python3 -m py_compile models_v2/gl3v/lgbm_nhsr/*.py; git status --short
EXPECT: 17 passed; rc 0; мои новые пути только models_v2/gl3v/lgbm_nhsr/, tests/test_gl3v_lgbm_nhsr.py, docs/plany/lgbm/nh/srav/, data/regen/gl3v_lgbm/nh/srav/
EVIDENCE: «17 passed, 13 warnings in 39.07s»; py_compile rc 0; новые мои пути — четыре из владения (остальные `??` — чужие листы p26, ryady, nhp26, nhry, tests nhry; `data/regen/gl3v/UPR8/` — прежнее); ничего не закоммичено; файлы ≤ 125 строк кода, тест 196

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
