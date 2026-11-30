# GATES Р7-SVOD10 — одна клетка «модель × горизонт» — одно число во всех материалах

Ветка `gl3-v`, рабочая копия `PhD_Vol_trading_gl3v`; без коммита. Выходы (`SVOD.md`, `COVERAGE/*`, `TAB/*`, `PRES/*`) на диске НЕ перезаписаны: `--write` выполнялся только для проверки правок
(копия выходов сохранена до записи и восстановлена побайтно после). Окончательную запись делает дирижёр после заморозки R10 в порядке: `tab3 --write` → `pres.build --write` → `cov.build --write` → `svod.build --write`
(слайды читают номер выпуска и версии из `TAB3_SNAPSHOT.json`, поэтому таблицы главы 3 пишутся первыми).

## Гейты

G1. «Текущая» = рекомендованная, «лучшая» = точная; версия, КЛ и число — из манифеста FIX; номер выпуска — поле `release` манифеста.
- CHECK: `python3 -W ignore -m pytest tests/test_gl3v_svod10_cells.py -q`
- EXPECT: 9 passed (оракул по JSON манифестов; выпуск; «лучшая» не минимум по строкам)
- EVIDENCE: `9 passed in 46.58s`; повтор в общем прогоне — `25 passed in 62.95s`

G2. Одна клетка — одно число в SVOD, COVERAGE, TAB и PRES (текущая и лучшая, версия, КЛ), мутант «клетка из другой версии» ловится.
- CHECK: `python3 -W ignore -m pytest tests/test_gl3v_svod10_cells.py::test_every_material_gives_the_same_number_and_version_for_each_cell tests/test_gl3v_svod10_cells.py::test_mutant_cell_from_other_version_is_caught_by_oracle tests/test_gl3v_svod10_cells.py::test_cross_material_comparison_catches_one_material_with_other_version -q`
- EXPECT: passed (12 клеток × 4 материала; три мутанта подмены числа версии пойманы, четвёртый — подмена в одном материале)
- EVIDENCE: входят в `9 passed` G1; 12 клеток в каждом из четырёх материалов, `compare(...) == []`

G3. Единый источник статусов: статус цели и завершения — `COVERAGE/STATUSY.csv` (генератор `cov/status.py`, правило «цель достигнута = М17 full рекомендованной ≤ цели»); таблица SVOD его только цитирует; расхождение очереди со статусом цели называется.
- CHECK: `python3 -W ignore -m pytest tests/test_gl3v_svod10_status_pres.py -q`
- EXPECT: 10 passed (правило без исключений для 12 клеток; детектор расхождения и его мутант; разбор журнала агентов; «сильнейшая» версия; база значимости)
- EVIDENCE: `10 passed in 23.97s`

G4. Значимость на слайдах — против точной версии; где точная не сильнейшая по М17 dev или база иная, сказано; слова «потолок» и «после просмотра» на каждом слайде с числами гибрида; номер выпуска на слайдах из снимка (нет номера — отказ).
- CHECK: `python3 -W ignore -m pytest tests/test_gl3v_svod10_pres.py -q`
- EXPECT: 6 passed
- EVIDENCE: `6 passed in 47.27s`

G5. Задачи агентов в `svod/build.py` — из `OTD/AGENTY.csv`, зашитого пути `docs/zadaniya/2026-11-27_gl3v_k3.md` в сборке нет.
- CHECK: `python3 -W ignore -m pytest tests/test_gl3v_svod10_pres.py::test_svod_takes_coders_from_agenty_not_from_hardcoded_task_file tests/test_gl3v_svod10_status_pres.py -q -k "agenty or coders"`
- EXPECT: passed (включая запятую внутри неэкранированного «итога» и нечисловое время — отказ)
- EVIDENCE: входит в G3 и G4 (все passed)

G6. `--check-known` svod и cov зелёные на дереве; `--check` четырёх генераторов зелёные после проверочной записи.
- CHECK: `python3 -W ignore -m models_v2.gl3v.svod.build --check-known`; `python3 -W ignore -m models_v2.gl3v.cov.build --check-known`; после `--write` — `--check` у `tab3`, `pres.build`, `cov.build`, `svod.build`
- EXPECT: rc 0 у всех
- EVIDENCE: svod: «известный ответ ок; мутантов поймано 26 из 26 …»; cov: «известный ответ ок: S, 12 ячеек, … счётчик 1 = 7»; после проверочной записи: tab3 «OK: выходы совпали с пересборкой по снимку», pres «OK», cov «сверка ок», svod «сверка ок». На восстановленных (старых) выходах `--check` красный: «нужен --write» (ожидаемо, см. выше).

G7. Существующие тесты групп не сломаны правкой (на проверочной записи).
- CHECK: `pytest tests/test_gl3v_cov_*.py tests/test_gl3v_tab3_*.py tests/test_gl3v_pres_*.py`; `pytest tests/test_gl3v_svod*.py tests/test_gl3v_m17_steps_svod.py`
- EXPECT: нет красных от правки
- EVIDENCE: cov+tab3+pres: 189 passed, 1 failed — `test_gl3v_pres_struct.py::test_slides_name_only_the_live_fix_release` XPASS(strict): дефект «выпуск R8 зашит в слайдах» исправлен, метку xfail снимает владелец теста; svod: 80 passed, 2 skipped, красный один — `test_gl3v_svod_fixstatus.py::test_real_fixed_statuses_have_manifest_and_green_check` («fix_h --check 5 красный» — не от правки, красный и до неё).

## Отступления и открытое

- ABANDON: нет.
- Общая таблица SVOD (12 столбцов) не менялась: столбцы 5 и 7 остаются привязаны к точной версии (их фиксируют существующие тесты); «текущая / лучшая / печать» вынесены в новую таблицу «Одна клетка — одно число» того же документа.
- Выходы не записаны (см. выше); до записи дирижёром `--check` svod, pres, cov, tab3 красные («нужен --write»). Метка xfail в `test_gl3v_pres_struct.py` подлежит снятию (чужой тест).
- Расхождение, оставленное владельцу `OCHERED.csv` (правит дирижёр): строка HAR-J «h22 — цель 0,900 не достигнута: цикл 5», а по правилу цель достигнута (0,8921 ≤ 0,9000); сводка печатает это в разделе «Одна клетка — одно число».
- `OTD/AGENTY.csv`: в строках 7f «итог» с неэкранированной запятой («+1,19 %»); сборка разбирает такие строки, но файл стоит перезаписать с кавычками (файл `otd/*` не мой).
- Роль «точная» не сильнейшая по М17 dev: HAR-J h5 (`T1-FULL-FINAL` вместо `T1c10.E1`), XGBoost h5 (`T2U.Kv.r2` вместо `T2S2.D1`); значимость гибрида посчитана против точной, против сильнейшей — нет (так и написано в слайде 13 и в SVOD). Роли по (126) — с R10, читаются из манифеста.
- Гибрид не подтверждён против сильнейшей версии: LightGBM h5 (p Холма 0,165), XGBoost h22 (0,165) — записано в таблице значимости слайда 13.
