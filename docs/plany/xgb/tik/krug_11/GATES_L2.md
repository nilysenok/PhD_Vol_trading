# GATES — лист К11-Л2 (ступени T28*: деревья на опорах круга 11, доли поправки, запрет на выходных), kodir, 07.12.2026

Файл написан до первой правки кода (07.12 22:1x); EVIDENCE заполнен по ходу (07.12 22:20 – 08.12 01:12). Статус: разработка; отложенная выборка не открывалась; метрики по новым ступеням — только dev (цель ≤ 31.12.2021); `POPYTKI.csv` не менялся (sha256 `c403fe83a7a7ecf1…` до и после); пары на full не открывались.
Имена: деревья новых опор — `T28{o}bt_5` → `T12_28{o}bt` (своя бумага), `T28{o}vt_5` → `T12_28{o}vt` (общие); у `st` деревья — готовые ячейки круга 10 `T12_27st12`, `T12_27stv100`. Производные — `T28{o}v{u}`, `T28{o}b{u}`, u ∈ {25, 50, 75, 100}; опора без деревьев — `T28{o}_0` (восемь опор).

## G1 — доля поправки в логарифме и запрет на выходных: чистая функция
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st35_dolya.py
EXPECT: зелёные; ŷ = опора + u·(деревья − опора) в ln; на сб/вс (weekday ≥ 5 по дате прогноза) ŷ = опора и при u = 100; мутанты «доля к RV, а не к ln», «запрет не применён при u = 100», «запрет по дате цели», «s² валидации от u = 100 для всех долей» пойманы
EVIDENCE: 8 passed in 2.15s (test_mutants_are_caught ×4 — каждый мутант на копии `st35_derive.py` нарушает контракт `contract()`; боевой код его проходит; test_share_endpoints_are_bitwise; test_share_is_linear_in_log_not_in_rv)

## G2 — производные ячейки на синтетике: u = 100 без запрета побитно равна ячейке деревьев (yhat, s2_tr, s2_val, остатки), с запретом — отличается только строками выходных; свои и общие деревья; ячейка без обучающих строк = опора
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st35_yachejki.py
EXPECT: зелёные; мутант «в обучение попала строка с целью в прогнозном году» пойман; s², остатки валидации — свои у каждой доли
EVIDENCE: 6 passed in 2.53s (own u100 побитно; выходные = опора и при u = 100; u25 в логарифме со своими s² и остатками; общие деревья; no_train; мутант цели в прогнозном году для своих и общих деревьев)

## G3 — ключи и реестр: подмена ряда опоры при том же ключе — промах; ступень опоры A читает ряд A, а не B; реестры круга 9/10 восстанавливаются
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st35_kljuch.py
EXPECT: зелёные; мутанты «ключ без sha ряда», «ступень на A читает ряд B» пойманы; имена, горизонты (1, 5, 22), источники по карточке п. 3; после `unregister()` ST29, ST32, STAGES прежние
EVIDENCE: 11 passed in 1.72s (ключ производной зависит от ряда, от ключа источника, от доли; общие деревья — от ключей всех 17 источников; мутанты: без sha ряда, ряд B вместо A, без ключа источника; `full_of` просит ряд по имени ступени; реестр: 8 × T28o_0, 7 опор × 2 семьи × 4 доли, регистрация и снятие)

## G4 — форма API для обёртки отчёта (stage_forms, form_frames, pair_readings, register) и раздел «API» в ZHURNAL_L2.md
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st35_formy.py
EXPECT: зелёные; ступени T28* → FORMS11; ступени других кругов → KeyError; раздел «API» в `krug_11/ZHURNAL_L2.md` есть
EVIDENCE: 3 passed in 1.66s (форма exp = exp(ŷ), dev = независимый QLIKE; KeyError для T27*, T26*, T12_27stv100; раздел «## API для обёртки отчёта» в журнале написан в 22:3x — до конца счёта)

## G5 — известный ответ на боевых данных (годы ≤ 2021): `T28o_0` = ряд опоры побитно; `T28stv100`, `T28stb100` без запрета на выходных = `T12_27stv100`, `T12_27st12` (yhat, s2, остатки) побитно
CHECK: python3 -m models_v2.gl3v.xgbtik.st35_sverka --st --h {1,5,22} --gody 2017,2018,2019,2020,2021 --bumagi SBER,LKOH,IRAO; python3 -m models_v2.gl3v.xgbtik.st35_sverka --nol
EXPECT: «максимум |Δ| = 0» по yhat, s2_tr, s2_val и остаткам; число сверенных ячеек; у T28o_0 — максимум |ŷ − опора| = 0
EVIDENCE: `--st`: h1, h5, h22 — «сверено ячеек 30; yhat = 0.0, s2_tr = 0.0, s2_val = 0.0, ost_yhat = 0.0, ost_y = 0.0»; `--nol`: 24 строки (8 опор × 3 h), по 85 ячеек, максимум |ŷ − опора| = 0.0 везде (повтор 08.12 01:10 — после полного счёта: все 24 строки с 0.0)

## G6 — замер времени ячеек и оценка всего счёта (HOD_L2.md), запуск в фоне `zapusk_L2.sh` (до 8 процессов), готовые не пересчитываются
CHECK: python3 -m models_v2.gl3v.xgbtik.st35_run --opora lpc62k,lpc62g,lpc62m,l0c62g,lxc62g,lxc62m,lpceg,st --proverka
EXPECT: запись оценки в HOD_L2.md до запуска; pid и команда продолжения; готово 459 из 459 по каждой из 88 ступеней, код возврата 0
EVIDENCE: оценка и замер — HOD_L2.md (записаны до запуска 22:17); запуск `nohup bash docs/plany/xgb/tik/krug_11/zapusk_L2.sh` (pid 35005, 22:17:15), «ВСЁ ГОТОВО 08.12.2026 01:06:42» в `log_k11/zapusk.log`; `--proverka` 08.12 01:11: код возврата 0, 88 из 88 ступеней «готово 459 из 459» (`krug_11/proverka_L2.txt`; 88 × 459 = 40 392 ячейки); ошибок «ОШИБКА» в журналах `log_k11/*.log`: 0; процессов st35_run после конца: 0

## G7 — оценка dev: OCENKA_dev_L2.csv (М17 dev по ступеням и формам, цель ≤ 31.12.2021) и сводка не шире 60 знаков
CHECK: python3 -m models_v2.gl3v.xgbtik.st35_ocenka; python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st35_ocenka.py
EXPECT: файл написан; ничего позже 2021 не печатается; сводка по опорам и h: dev опоры без деревьев, лучшая пара (общие, своя бумага)
EVIDENCE: «окно dev: записано 2995 строк в krug_11/OCENKA_dev_L2.csv» (08.12 01:12); сводка (ширина ≤ 60, проверена тестом `test_svodka_picks_min_dev_per_family_and_fits_width`) — в ZHURNAL_L2.md раздел «dev»; ячеек «не готовы»: 0

## G8 — регрессия: полный набор тестов пакета; существующие файлы не менялись; POPYTKI.csv не менялся
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > docs/plany/xgb/tik/krug_11/pytest_L2.txt; git status --short | grep -v '^??'; shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv
EXPECT: красные — только 5 известных (`sravn_k7_version` ×3, `tabl_k7_real`, `tabl_real`); `git status` без M в моих файлах; sha POPYTKI.csv прежний
EVIDENCE: «5 failed, 1706 passed in 822.13s» (07.12 23:5x–00:06; красные — ровно пять известных: sravn_k7_version ×3, tabl_k7_real, tabl_real); `git status` показывает M только в файлах листа К11-Л3 (`PROSMOTRY.csv`, `krug_10/OTCHET_KRUG_10.md`, `st22_stages.py`, `st30_*.py`) — мои файлы все новые (`??`); sha POPYTKI.csv `c403fe83a7a7ecf1…` до и после. Оговорка: первый полный прогон (22:5x) дал 6 красных — шестой `st32_kljuch::test_registry_names_horizons_sources` (в ST32 оставались ступени круга 11 из-за регистрации листом К11-Л3 в `st22_stages`, который он дописывал); после его правки зелёный (11 passed в 1.61 с), в повторном полном прогоне красных пять.

## ABANDON
(нет)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
