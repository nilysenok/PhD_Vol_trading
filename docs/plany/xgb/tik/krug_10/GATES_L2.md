# GATES — лист К10-Л2 (ступени T27* на опорах круга 10, счёт ячеек), kodir, 07.12.2026

Файл написан до первой правки кода; EVIDENCE заполнен по ходу (07.12 20:3x–21:5x). Статус: разработка; отложенная выборка не открывалась; метрики только dev (цель ≤ 31.12.2021); `POPYTKI.csv` мной не менялся.

## G1 — ряд опоры по имени, начальное приближение деревьев = `opora` ряда без сдвига; строка без пары в ряду / дубль ключа — ошибка
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st32_opora.py
EXPECT: зелёные; `bm == opora` побитно; порядок строк панели сохранён; имя опоры → модуль ряда (p1/p2 — st25, g/m — st28, прочие 13 имён — st31)
EVIDENCE: 7 passed in 1.05s

## G2 — ячейки на ряде опоры: T27o_0 = опора побитно; деревья, общие деревья, 0,25 поправки; ячейка без обучающих строк настройки = опора без деревьев
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st32_yachejki.py
EXPECT: зелёные; мутанты «base_margin не равен ряду опоры (регрессия внутри ячейки)», «строки без опоры в обучении», «доля 0,25 → 0,5», «в обучение попала строка с целью в прогнозном году» пойманы
EVIDENCE: 10 passed in 1.16s (test_mutant_regression_inside_cell, test_rows_without_opora_never_in_training_or_validation, test_mutant_share_half, test_mutant_target_in_forecast_year_in_pool)

## G3 — ключ ячейки: подмена ряда опоры при том же ключе даёт промах; ступень опоры A читает ряд опоры A, а не B
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st32_kljuch.py
EXPECT: зелёные; мутанты «ключ без sha ряда», «ступень на опоре A читает ряд опоры B» пойманы; реестр: 13 × T27o_0, цепочки деревьев — по именам и горизонтам карточки (h 1, 5, 22; u25 — 5, 22)
EVIDENCE: 11 passed in 1.01s

## G4 — формы и API для обёртки отчёта (stage_forms, form_frames, pair_readings), реестр ступеней круга 10 не ломает реестры круга 9
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st32_formy.py tests/test_gl3v_xgbtik_st29_kljuch.py tests/test_gl3v_xgbtik_st29_formy.py
EXPECT: зелёные; ступень круга 10 → формы FORMS11; после снятия регистрации ST29 равен прежнему
EVIDENCE: 43 passed in 2.88s вместе со всеми st32 (st32_formy — 2, st29_kljuch + st29_formy зелёные); снятие регистрации — test_register_adds_stages_to_round9_registry_and_unregister_restores

## G4а — правило пустого якоря (опоры с графиком k: у всех бумаг нет обучающих строк настройки якоря 2017)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st32_pustoj_yakor.py
EXPECT: зелёные; общие деревья пустого якоря — опора без деревьев; пустой год не входит в общий выбор; прежний код молча «обучает» на пустом пуле (тест фиксирует)
EVIDENCE: 5 passed; все st32 вместе: 35 passed in 3.36s

## G5 — замер времени ячейки на боевых данных (в ячейки ничего не пишет)
CHECK: OMP_NUM_THREADS=1 PYTHONPATH=. python3 docs/plany/xgb/tik/krug_10/zamer_L2.py lp62k
EXPECT: время ячейки настройки, пула 17; оценка всего счёта — в HOD_L2.md
EVIDENCE: 20:31 `T27lp62k12_5` h5 2019 SBER 12,2 с; h22 2018 5,8 с; `T27lp62kv100_5` h5 2019 0,8 с; оценка — HOD_L2.md (рядов st31 к тому времени уже были)

## G6 — известный ответ на боевых данных: T27o_0 = ряд опоры побитно (даты прогноза 2017–2021)
CHECK: python3 -m models_v2.gl3v.xgbtik.st32_sverka --nol lp62k,st,l062k,lpeg
EXPECT: максимум |ŷ − опора| = 0 по трём h
EVIDENCE: 20:36 «T27lp62k_0 h1: строк 21454, максимум 0; h5: 21386, 0; h22: 21097, 0» и то же у st, l062k, lpeg; М17 dev T27lp62k_0 (exp 0,2941 / 0,4027 / 0,5462; T2a 0,2765 / 0,3757 / 0,5078) = `OPORY_K10_dev.csv` К10-Л1

## G7 — счёт: T27o_0 для 13 опор; цепочки с деревьями — выбранная опора (lp62k) и st; якоря 2017–2021 раньше 2022–2025
CHECK: python3 -m models_v2.gl3v.xgbtik.st32_run --opora lp62k,st --proverka; python3 -m models_v2.gl3v.xgbtik.st32_run --opora l062k,l062g,l0ek,l0eg,ls62k,ls62g,lsek,lseg,lp62g,lpek,lpeg --tolko-nol --proverka
EXPECT: «готово N из N» по каждой ступени; иначе в отчёте pid, команда `zapusk_L2.sh`, готово из
EVIDENCE: 21:35: T27lp62k_0, T27lp62kv100_5, T12_27lp62kv100, T27lp62k12_5, T12_27lp62k12 — по 459 из 459 (без обучающих строк 51 у четырёх, 0 у T27_0), T27lp62ku25 — 306 из 306 (34); те же шесть у st — 459 / 306 из тех же, без обучающих строк 0; T27o_0 всех остальных 11 опор — 459 из 459; ошибок в журналах `log_k10/` нет; `ВСЁ ГОТОВО 21:32:24` в `log_k10/zapusk.log`

## G8 — оценка dev: OCENKA_dev_L2.csv (ступени × формы; рядом HAR-J K14, опоры без деревьев, прообразы на старой опоре); ничего позже 2021
CHECK: python3 -m models_v2.gl3v.xgbtik.st32_ocenka && head -3 docs/plany/xgb/tik/krug_10/OCENKA_dev_L2.csv
EXPECT: файл записан, строки у всех готовых ступеней; в выводе нет чисел по 2022+
EVIDENCE: файл записан, чтение — окно dev (parquet с фильтром tdate ≤ 2021-12-31); таблица — в ZHURNAL_L2.md

## G9 — все тесты пакета вместе (после моих)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > docs/plany/xgb/tik/krug_10/pytest_L2.txt 2>&1; grep -E "passed|failed" docs/plany/xgb/tik/krug_10/pytest_L2.txt
EXPECT: красные — только остаток X-025 (sravn_k7_version ×3, tabl_k7_real, tabl_real); стражи реестра — по результату К10-Л3
EVIDENCE: 21:4x «5 failed, 1561 passed in 350.11s»; красные ровно пять ожидаемых (sravn_k7_version ×3, tabl_k7_real, tabl_real); три стража реестра зелёные (К10-Л3 их починил к этому моменту)

## G10 — запреты: POPYTKI.csv не менялся мной, существующие файлы пакета и тесты не менялись, ничего не закоммичено
CHECK: git status --short -- models_v2 tests
EXPECT: мои — только новые файлы `??` (st32_*, test_*st32_*); изменённые `M` — чужие (К10-Л3)
EVIDENCE: `M` только у st22_stages, sravn_data, st30_* (К10-Л3); у меня — только `??` st32_* и test_gl3v_xgbtik_st32_*; POPYTKI.csv менял К10-Л3 (открытие круга 9), не я; коммитов не делал
