# GATES — В14-ITOG, kodir, 05.12.2026 (начато 03:39 MSK по `date`, закрыто 04:00)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `G=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. До работы: охрана красная (5 из 5 тестов), `lgbm_itog --check` и `lgbm_srav --check` зелёные.

## G1 — охрана ворот зелёная: таблица пакетов содержит все восемь версий ворот, счётные утверждения следуют таблице
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: все passed (до правки — 5 failed)
EVIDENCE: до правки «5 failed in 3.39s» (нет пакета ворот в таблице охраны: H1-5.OBA, H22-11.ENS.K, H22-18.ENSK1.K; H5-7.SREZ без результата); после — «16 passed in 27.52s»

## G2 — мутант «байт в замыкании» красен для каждого из семи пакетов ворот (тест параметризован по таблице пакетов)
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q -k mutant
EXPECT: passed; число параметров = числу пакетов в таблице (h22f, h1f, h22g, h22k, h22m, h1g, h5a)
EVIDENCE: «13 passed, 3 deselected»: 7 тестов по пакетам (байт в `<пакет>/closure.py` краснит ворота пакета и вложенных; набор зафиксирован в OWN_HITS) + 4 общих (`lgbm_itog/load.py`, `calc.py`, `__init__.py` → H1-5.VOL и H1-5.OBA; `common/m17.py` → все 8) + модули таблиц вне замыкания + строка таблицы мутантов

## G3 — load.py, calc.py, __init__.py пакета lgbm_itog побайтно равны коммиту 9b63e9311
CHECK: for f in load calc __init__; do git show 9b63e9311:models_v2/gl3v/lgbm_itog/$f.py | cmp - models_v2/gl3v/lgbm_itog/$f.py; done; sha замыкания — G1
EVIDENCE: «cmp load rc=0», «cmp calc rc=0», «cmp __init__ rc=0»; тест `test_lgbm_itog_files_in_h1_closure_equal_gate_commit_bytes` (sha256 трёх файлов) — passed

## G4 — в таблицах итога четыре новые версии; М17 full и dev каждой = VOROTA_REZULTAT (до 1e-9), sha ряда = ворота
CHECK: python3 -m models_v2.gl3v.lgbm_itog --check --data-root $G && grep -c FAIL docs/plany/lgbm/itog/ITOG_SVERKA.csv
EXPECT: «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ», число FAIL = 0
EVIDENCE: «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ; сверка ok»; FAIL в ITOG_SVERKA / FILES / SLOZHNOST = 0 / 0 / 0; 34 строки сверки новых версий, максимум Δ = 4,55e-7 (М17 dev H5-7.SREZ к известному ответу 0,361472 с допуском 6e-7; остальные 0 в 9 знаках)

## G5 — прежние строки ITOG и SRAV не изменились (сверка до и после по версиям и годам)
CHECK: копия `itog/` и `srav/` до работы (scratch) против текущих: diff, число строк `<` (удалено или изменено)
EXPECT: 0 по каждому csv
EVIDENCE: ITOG_SUMMARY / YEARS / 2019 / SVERKA / FILES / SLOZHNOST: 0 / 0 / 0 / 0 / 0 / 0 (добавлено 4 / 36 / 12 / 37 / 4 / 4); SRAV_HARJ 0 (добавлено 84), SRAV_SVERKA 0 (4); VERSII, SLOZHNOST, VERSII_SRAV 0; ITOG.md — одна строка (счётчик сверки). Тест `test_old_rows_unchanged_known_numbers_of_previous_release` — passed

## G6 — таблица владельца «Число — Цель — Сейчас — К цели % — Планка»: шесть чисел и h22 с сигналом, числа из файлов
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_v14.py -q -k vladelets; grep -n "## 11. Таблица владельца" docs/plany/lgbm/itog/ITOG.md
EXPECT: passed; раздел есть
EVIDENCE: «12 passed»; раздел 11 `ITOG.md`, `ITOG_VLADELEC.csv` (8 строк: 6 + две h22 с сигналом); числа равны VOROTA_REZULTAT (1e-9) и T19K.csv / lgbm_h5a

## G7 — QLIKE по годам 2017–2025 итоговых версий в двух усреднениях (вид (а) по бумагам, вид (б) по строкам) — в ITOG.md и ITOG_YEARS.csv
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_v14.py -q -k years
EXPECT: passed; в ITOG_YEARS.csv по 9 строк на каждую из четырёх новых версий
EVIDENCE: «6 passed»; независимый счёт по ряду (циклы по бумагам и годам, QLIKE r − ln r − 1) = таблицы до 1e-8 для всех четырёх версий в обоих видах; у H5-7.SREZ по годам = by_year ворот до 1e-9; разделы 2, 3, 13 ITOG.md

## G8 — 2019: тест отдельным прогоном (OBA 0,2648; VOL 0,2703; GF175 0,404545; SREZ 0,386889 вызовом lgbm_h5a; ENS.K 0,411600; ENSK1.K 0,392764) и строки 2019 общего ряда
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_v14.py -q -k t2019
EXPECT: passed (SREZ — 0,386889 до 6e-7; остальные — T19K.csv до 1e-9)
EVIDENCE: «3 passed»; SREZ 0,386888701 (Δ 3,0e-7), GF175 0,404545078 (Δ 7,8e-8); строки 2019 общего ряда full = T19K.csv `m17_common_prev_calendar` у пяти версий, Δ 0; SREZ 2019 = by_year ворот, Δ 0

## G9 — сложность итоговых версий (входы, деревья, листья, обучения) из LISTYA.csv / журналов; строка на версию
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_v14.py -q -k slozh
EXPECT: passed
EVIDENCE: «2 passed»; OBA: 238 входов, 409,7 деревьев, листья 3353,5 / 3353,5 / 3462,1 (LISTYA.csv, 81 модель); ENS.K, ENSK1.K — те же ряды F3 и MON, что у прежних (sha MON совпадают); SREZ = GF175 + один вес среза

## G10 — SRAV: четыре новые версии против HAR-J K11.Jl15; окна full, 2017–2021, 2022–2025, по годам; p DM по определению stat/core.py; прежние строки на месте
CHECK: python3 -m models_v2.gl3v.lgbm_srav --check && python3 -m pytest tests/test_gl3v_lgbm_srav.py tests/test_gl3v_lgbm_srav_v14.py -q
EXPECT: «OK: файлы совпадают с пересчётом»; passed
EVIDENCE: «OK: файлы совпадают с пересчётом, sha рядов проверены»; «24 passed»; DM по годам и подпериоду = независимый расчёт циклами (rel 1e-9); М17 HAR-J = README (0,488425; 0,725221; 0,882000); сумма дат и строк по годам = full; М17 подпериодов = ITOG_FINAL.csv до 2e-9

## G11 — тесты своих добавлений на синтетике с мутантами падают на мутанте и проходят на правке
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog_v14.py tests/test_gl3v_lgbm_itog_session.py tests/test_gl3v_lgbm_itog.py tests/test_gl3v_lgbm_srav.py tests/test_gl3v_lgbm_srav_v14.py -q
EXPECT: все passed
EVIDENCE: «89 passed in 8.36s»; мутанты: перевёрнутый знак «К цели», перепутанные версии h22, префикс столбца зёрен (F вместо G), чтение без предиката даты, чужой sha, dev за допуском, окно без 2021 года, одно зерно вместо среднего

## G12 — проверки ворот зелёные
CHECK: lgbm_h1f --check; lgbm_h1g --check --cand H1-5.OBA --data-root $G; lgbm_h5a --check --cand H5-7.SREZ; lgbm_h22m --cand H22-11.ENS.K --check; lgbm_h22m --cand H22-18.ENSK1.K --check
EXPECT: замечаний 0 / check: OK (пять команд)
EVIDENCE: «check H1-5.VOL: замечаний 0»; «check H1-5.OBA: замечаний 0»; «check: OK»; «check: OK»; «check: OK» (после правок, 03:57)

## G13 — ограничения: отложенная выборка не открывалась, писали только в своё владение, не коммитили
CHECK: git status --short; git diff --cached --name-only
EXPECT: изменены только свои пути; в индексе пусто; пакеты ворот и VOROTA.csv не тронуты
EVIDENCE: индекс пуст (0 файлов); `git diff -- lgbm_h1f lgbm_h1g lgbm_h5a lgbm_h22m lgbm_h22k lgbm_t19 VOROTA.csv` пусто; изменены: tests/test_gl3v_lgbm_{vorota_sha,itog,itog_session,srav}.py, новые tests/test_gl3v_lgbm_{itog,srav}_v14.py, models_v2/gl3v/lgbm_itog/{session,refs,tables,render}.py + новый itogovye.py, models_v2/gl3v/lgbm_srav/{calc,readers,render,spec}.py, docs/plany/lgbm/itog/*, docs/plany/lgbm/srav/*. Прочие неотслеживаемые каталоги (gipotezy_h5_r5, proverka/F14, lgbm_h5b, test_gl3v_lgbm_h5b.py) — других листов. Чтение рядов full — с предикатом date < 2026-03-02; fwd / OTL / PROTOKOL_OTLOZH, .env не открывались

## G14 — одна команда пересборки таблиц; полный отчёт
CHECK: python3 -m models_v2.gl3v.lgbm_itog --write --data-root $G && python3 -m models_v2.gl3v.lgbm_srav --write; затем те же с --check; ls docs/plany/lgbm/itog/OTCHET_V14_ITOG.md
EXPECT: обе --check «равны»; файл отчёта есть
EVIDENCE: --write обеих — «записано: …»; --check — «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ; сверка ok» и «OK: файлы совпадают с пересчётом, sha рядов проверены»; `OTCHET_V14_ITOG.md` создан

## Реестр
закрыто 14 из 14; ABANDON: 0; pending: 0
