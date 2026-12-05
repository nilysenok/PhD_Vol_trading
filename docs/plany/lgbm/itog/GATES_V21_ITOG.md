# GATES — В21-ITOG, kodir, 05.12.2026 (начато 16:16 MSK по `date`, закрыто 16:30)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `G=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. До работы: `lgbm_itog --check --data-root $G` и `lgbm_srav --check` зелёные; три замороженных файла равны `9b63e9311` (diff пуст); копии `itog/` и `srav/` до работы — в scratch (`before/`).

## G1 — load.py, calc.py, __init__.py побайтно равны коммиту 9b63e9311 (до и после)
CHECK: git diff 9b63e9311 -- models_v2/gl3v/lgbm_itog/load.py models_v2/gl3v/lgbm_itog/calc.py models_v2/gl3v/lgbm_itog/__init__.py | wc -l
EXPECT: 0
EVIDENCE: до работы — пусто; после — «0»; в `git status` эти три файла не значатся изменёнными

## G2 — охрана ворот остаётся зелёной
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: 17 passed
EVIDENCE: «17 passed, 13 warnings in 31.13s» (после всех правок)

## G3 — ITOG.md, раздел 15 «Устойчивость h22»: М17 full BAG 0,889434 и BAGK1 0,867029 и годы 2017–2025 равны `VOROTA_REZULTAT.csv`; `.K` рядом (0,863762 / 0,839556); сборщик сверяет и отказывает при расхождении
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_ustoj.py -q
EXPECT: passed (известные ответы, годы, независимый пересчёт рядов, мутанты)
EVIDENCE: «22 passed» в файле; `ITOG_USTOJ_SVERKA.csv` — 47 строк, FAIL 0 (М17 full и 9 лет у каждого ряда, строки, даты, sha ряда проверяется до чтения, `.K` по годам, сумма вкладов); мутант «вклад по строкам года» краснит 3 теста, до возврата кода

## G4 — разности по годам и вклад каждого года в разность М17 (сумма вкладов = разность М17 до 1e-12)
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_ustoj.py -q -k "vklad or year_contrib or k_rows"
EXPECT: passed
EVIDENCE: passed; независимый счёт по рядам (циклы, QLIKE r − ln r − 1): сумма вкладов = разность М17 до 1e-12 у обеих пар; BAG − ENS.K = +0,025672, BAGK1 − ENSK1.K = +0,027473

## G5 — число открытий full 10 (h1 — 2, h5 — 1, h22 — 7), список ворот из `VOROTA.csv`
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_ustoj.py -q -k otkryt
EXPECT: passed
EVIDENCE: passed (3 теста: счёт и разбивка из VOROTA.csv, таблица = файлы ворот, мутант «статус не разрешено» даёт 9); в ITOG.md «Открытий full за сессию — **10** (h1 — 2, h5 — 1, h22 — 7)»

## G6 — таблица владельца: столбец «Сейчас» не изменился; к строкам h22 примечание с устойчивой оценкой
CHECK: diff ITOG.md до/после; python3 -m pytest tests/test_gl3v_lgbm_itog_ustoj.py -q -k "section_15 or owner_csv"
EXPECT: «<» = 0 строк; passed
EVIDENCE: diff раздела 11 — только добавленный абзац «Примечание к строкам h22» (0 строк «<»); «Сейчас» h22: 0,8638 и 0,8396 как прежде; ITOG_VLADELEC.csv без изменений (0 / 0)

## G7 — SRAV_HARJ.md: BAG и BAGK1 против HAR-J K11.Jl15 на тех же строках (М17, разность %, p DM; full и 2022–2025); sha ряда HAR-J = записанному
CHECK: python3 -m pytest tests/test_gl3v_lgbm_srav_bag.py -q; python3 -m models_v2.gl3v.lgbm_srav --check
EXPECT: passed; «OK: файлы совпадают»
EVIDENCE: «16 passed» (в файле); «OK: файлы совпадают с пересчётом, sha рядов проверены»; sha HAR-J h22 8584c5d6… сверен до чтения (мутант чужого sha — отказ до чтения); DM = независимый счёт rel 1e-9; мутант «лаг h = 1» краснит 4 теста

## G8 — прочие разделы ITOG.md и SRAV_HARJ.md без изменения чисел: diff до/после — только добавления
CHECK: diff scratch/before/{itog,srav}/* против текущих: число строк «<»
EXPECT: 0 строк «<» во всех прежних файлах
EVIDENCE: ITOG.md «<» 0, «>» 59; SRAV_HARJ.md «<» 0, «>» 44; все прежние csv (ITOG_*, SLOZHNOST, VERSII, SRAV_HARJ.csv, SRAV_SVERKA.csv, VERSII_SRAV, HARJ_SRC) — 0 / 0; новые файлы: ITOG_USTOJ.csv, ITOG_USTOJ_SVERKA.csv, SRAV_BAG.csv, SRAV_BAG_SVERKA.csv

## G9 — сборка идемпотентна: второй запуск `--write` не меняет файлы
CHECK: shasum -a 256 itog/ITOG*.csv itog/ITOG.md srav/SRAV* после первого и второго `lgbm_itog --write && lgbm_srav --write`; cmp
EXPECT: суммы равны
EVIDENCE: «IDEMPOTENT 16 files»; тесты `test_build_is_idempotent_and_equals_written_files`, `test_outputs_without_bag_are_old_and_with_bag_are_deterministic` — passed

## G10 — ничего ≥ 2026-03-02, fwd/OTL не читалось; ряды full — только открытые воротами, с предикатом и sha
CHECK: тесты на предикат и отказ при неверном sha; вывод `lgbm_itog --write`: «последняя дата в расчёте»
EXPECT: passed; 2025-12-30
EVIDENCE: «последняя дата в расчёте: 2025-12-30 (< 2026-03-02: True)»; тесты `series_read_has_date_predicate…` (оба пакета: фильтр на каждом чтении, мутант без фильтра → отказ) и `series_wrong_sha…` (чтение не начато) — passed; читались только `h22bag/vorota/H22-60.BAG*.full.h22.parquet`, `.K` ряды из VERSII.csv, HAR-J h22

## G11 — тесты пакетов зелёные
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog.py tests/test_gl3v_lgbm_itog_session.py tests/test_gl3v_lgbm_itog_v14.py tests/test_gl3v_lgbm_itog_ustoj.py tests/test_gl3v_lgbm_srav.py tests/test_gl3v_lgbm_srav_v14.py tests/test_gl3v_lgbm_srav_bag.py -q
EXPECT: все passed
EVIDENCE: «127 passed in 15.50s» (в `test_gl3v_lgbm_itog.py` — два прежних теста дополнены ключом `ITOG_USTOJ_SVERKA.csv` в подставном словаре)
