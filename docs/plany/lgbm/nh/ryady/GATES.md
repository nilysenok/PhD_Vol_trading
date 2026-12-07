# GATES — В33-RYADY: ряды и дневные потери для гибрида, kodir, 07.12.2026 (гейты записаны 20:36:45 MSK по `date`, до первой правки; EVIDENCE — 20:57:28)

Примечание: на 07.12 после листа В34-RYADY2 файлов 58, см. `OTCHET_RYADY2.md`.

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Числа ворот — Л-036, Л-040; полные знаки — файлы `VOROTA_*.csv`, `T19E_N+O.json`.

## G1 — повтор h1 теста 2019, вид `PO`: М17 теста равна записанной 0,2675700134 до 1e-9, валидация 2018 — 0,3340575827 до 1e-9
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry --h1t19 --vid PO` (замков ворот не трогает, пишет только в `data/regen/gl3v_lgbm/nh/ryady/`)
EXPECT: |Δ| ≤ 1e-9 по обоим числам; иначе стоп и разбор
EVIDENCE: закрыт (20:52:40). `повтор h1 т2019 PO: М17 теста 0.267570013 (записано 0.267570013), валидация 0.334057583 (записано 0.334057583); Δ {'test': 5.55e-17, 'val2018': 0.0}; строк ряда 8602`; `H1T19_PO.json`: accepted true, n_test 4284.

## G2 — то же для вида `P`: 0,2663907158 и валидация 0,3571369343 до 1e-9
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry --h1t19 --vid P`
EXPECT: |Δ| ≤ 1e-9 по обоим
EVIDENCE: закрыт (20:55). `повтор h1 т2019 P: М17 теста 0.266390716 (записано 0.266390716), валидация 0.357136934 (записано 0.357136934); Δ {'test': 0.0, 'val2018': 5.55e-17}; строк ряда 8602`.

## G3 — пакет собран: ряды и потери full (h1, h5, h22 б/с и с/с) и тест 2019 (h1 PO и P, h5 N+O, h22 P б/с и с/с), parquet и csv
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry --build`
EXPECT: файлы по перечню README; схема `ticker, date, tp, f, rv, step, versiya` (+`loss, god, v_m17, tp_le_2025`)
EVIDENCE: закрыт (20:57:28), rc 0: `собрано файлов данных: 40; строк: full_h1 39492, full_h5 39492, full_h22 39488, full_h22k1 39488, T2019_h1 8602, T2019_h1P 8602, T2019_h5 8517, T2019_h22 4284, T2019_h22k1 4284`. Схема — тест `test_schema_of_all_files_and_row_counts` (passed).

## G4 — М17 по файлам потерь равна воротам до шести знаков (чтение А), чтение Б рядом; двумя путями (из `loss` и `lgbm_nhc.chtenie`)
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry --check`
EXPECT: все строки «ок»; rc 0
EVIDENCE: закрыт, rc 0, девять строк «ок»: h1 full 0.359757; h5 0.625507; h22 б/с 0.848841; с/с 0.823033; т2019 PO 0.267570; P 0.266391; h5 N+O 0.371057; h22 0.415257 / 0.396870; чтение Б full: 0.359885 / 0.625923 / 0.851982 / 0.826227 (= Л-037). HAR-J K14 по её файлам потерь равна записке (6 строк «ок»).

## G5 — ключи рядов совпадают с рядами HAR-J K14 на тех же датах; расхождения списком
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry --check` (раздел ключей), список — `KLYUCHI_HARJ.md`, `KLYUCHI_HARJ_SPISOK.csv`
EXPECT: число и список расхождений записаны; ничего не скрыто
EVIDENCE: закрыт. Совпали полностью: h1 full, h5 full, h1 т2019 (PO и P). Расхождения: h22 full — 4 строки только у HAR-J (rv = 0); h5 т2019 — 85 строк только у HAR-J (5 последних дат 2018 года, цель после 31.12.2018); h22 т2019 — 4318 строк 2018 года только у HAR-J (прогон h22 сохранил только 2019). `tp` на общих ключах везде равен; «только наши» — 0.

## G6 — `SHA256SUMS.txt`, `README.md`, `ZAPISKA_GIBRIDU.md` (таблицы ≤ 60 знаков)
CHECK: `(cd data/regen/gl3v_lgbm/nh/ryady && shasum -a 256 -c ../../../../../docs/plany/lgbm/nh/ryady/SHA256SUMS.txt | grep -vc OK)`; ширина таблиц — тест `test_docs_tables_not_wider_than_60`
EXPECT: 0 строк не-OK; тест passed
EVIDENCE: закрыт. 40 файлов OK, не-OK: 0; тесты `test_sha256sums_match_files`, `test_docs_tables_not_wider_than_60` passed.

## G7 — тесты: схема, М17 из потерь = ворота, мутант «потеря h5 по среднему прогнозу зёрен» ловится, граница дат
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nhry.py -q`
EXPECT: passed, 0 failed
EVIDENCE: закрыт. `12 passed`. Мутант: М17 h5 по QLIKE среднего прогноза 0,625410 против 0,625507 (разность 9,7e-5 > допуска ворот 5e-7), проверка ворот красная на `full_h5` и только на нём. До исправления порядка столбцов и порога один тест падал (правка моя, в тесте и коде пакета).

## G8 — охрана ворот и соседние тесты не затронуты; существующие файлы не изменены
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q` и `git status --short -- models_v2 tests docs/plany/lgbm/nh/h1 docs/plany/lgbm/nh/sloj docs/plany/lgbm/nh/t19e data/regen/gl3v_lgbm/nh/h1 | grep -v '^??'`
EXPECT: 17 passed; изменённых отслеживаемых файлов нет
EVIDENCE: закрыт. `17 passed`; изменённых отслеживаемых файлов в этих путях нет (новые каталоги `??` — только листы волны 33).

## G9 — строки позже 03.02.2026 не читались (предикат/отказ в коде), отложенная выборка не открывалась
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nhry.py -q -k boundary` и `grep -rniE "fwd|OTL|PROTOKOL_OTLOZH" models_v2/gl3v/lgbm_nhry tests/test_gl3v_lgbm_nhry.py`
EXPECT: тест passed; grep пуст (rc 1)
EVIDENCE: закрыт. `test_date_boundary_03_02_2026_passes_04_02_and_02_03_refused` passed (03.02 проходит; 04.02 и 02.03 — отказ и предикат чтения); grep rc 1 (пуст).

## В34-RYADY2 — строки 05.01–03.02.2026 (kodir, 07.12.2026); гейты G10–G15 дописаны до сборки; прежние G1–G9 не менялись

## G10 — 18 новых файлов в `ryady_2026/` (h1, h5 + зёрна, h22 б/с и с/с; parquet и csv; ряд и потери); прежние 40 файлов данных не перезаписаны
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry.y2026 --build; ls data/regen/gl3v_lgbm/nh/ryady/ryady_2026 | wc -l`
EXPECT: 4 ряда + 4 потерь + 1 зёрна, ×2 формата = 18; строки 442 / 374 / 85 / 85
EVIDENCE: закрыт. «новых файлов данных: 18; строк: Y2026_h1 442, Y2026_h5 374, Y2026_h22 85, Y2026_h22k1 85»; `wc -l` = 18; повторный `write_all` — `FileExistsError` (тест `test_y2026_keys_equal_harj_y2026_and_no_overwrite`).

## G11 — М17 строк 2026 из новых файлов = `DVA_PERIODA.md` до шести знаков; бумаг 17; второй путь (по ряду/зёрнам) равен до 1e-12
CHECK: `python3 -m models_v2.gl3v.lgbm_nhry --check`
EXPECT: h1 0,481468; h5 0,503900; h22 б/с и с/с 0,555776; строк 442 / 374 / 85 / 85; rc 0
EVIDENCE: закрыт, rc 0: «ок Y2026_h1 М17 2026 0.481468 … строк 442, бумаг 17», h5 0.503900 (374), h22 0.555776 (85), h22k1 0.555776 (85); второй путь — те же шесть знаков.

## G12 — М17 2017 — 03.02.2026 по объединению файлов пакета (full + 2026)
CHECK: тот же `--check` (`y2026.m17_period`); тест `test_y2026_m17_equals_recorded_six_digits_and_period_union`
EXPECT: 0,361103 / 0,624366 / 0,848211 / 0,822459
EVIDENCE: закрыт: 0.361103 / 0.624366 / 0.848211 / 0.822459, тест passed.

## G13 — ключи против `Y2026` HAR-J K14 (`ITOG2/ryady_2026`); расхождения списком
CHECK: тот же `--check` (раздел «ключи Y2026_…»)
EXPECT: число расхождений записано, ничего не скрыто
EVIDENCE: закрыт. Расхождений нет: у нас 442 / 374 / 85 / 85, у HAR-J 442 / 374 / 85, только у нас 0, только у HAR-J 0, разный tp 0.

## G14 — ни одной строки с датой или целью позже 03.02.2026; 03.02 проходит, 04.02 и 02.03.2026 — отказ (код и тест)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nhry.py -q -k "y2026_boundary or check_part"`; `grep -rniE "fwd|OTL|PROTOKOL_OTLOZH" models_v2/gl3v/lgbm_nhry tests/test_gl3v_lgbm_nhry.py`
EXPECT: passed; grep пуст (rc 1)
EVIDENCE: закрыт. Тесты passed; grep rc 1. В файлах: max(date) = 02.02.2026, max(tp) = 03.02.2026.

## G15 — суммы: прежние 40 строк не изменились, `shasum -c` до и после; тесты пакета; мутант «строка 2026 года в файле full» ловится
CHECK: `(cd data/regen/gl3v_lgbm/nh/ryady && shasum -a 256 -c ../../../../../docs/plany/lgbm/nh/ryady/SHA256SUMS.txt | grep -vc ': OK')`; `head -40 SHA256SUMS.txt | cmp - <копия до>`; `python3 -m pytest tests/test_gl3v_lgbm_nhry.py -q`
EXPECT: до: 40 OK, 0 не-OK; после: 58 OK, 0 не-OK; cmp тихий; тесты passed
EVIDENCE: закрыт. До: 40 OK / 0; после: 58 OK / 0; первые 40 строк побайтно равны копии до правки; `19 passed` (7 новых), вместе с `vorota_sha` — 36 passed. Мутант: проверка года в full отказывает, М17 full_h1 сдвигается > 1e-4, `sverka.numbers` краснеет на `full_h1`.

## Реестр
закрыто 9 из 9 (В33) и 6 из 6 (В34); ABANDON: 0; pending: 0
