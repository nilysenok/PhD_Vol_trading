# GATES — круг 7, лист Л4 (Т20л, Т20ок), модули st18_*, 05.12.2026

Основа: `docs/plany/xgb/tik/zadaniya/KRUG_7.md` (разд. «Общее», «Лист Л4»), `templates/GATES.md`. Только h5 и h22; числа full и 2019 не печатаются и не смотрятся; оценка — только dev (дата цели ≤ 31.12.2021). Гейты написаны до первой правки; EVIDENCE заполнено после счёта (19:15).

## G1 — столбцы скачков: jump — день t, jump_lag1 — день t−1, jump_lag5 — день t−5 (по строкам бумаги, до 2021 включительно)
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st18_real.py -q -k jump`
EXPECT: passed, 0 failed
EVIDENCE: 2 passed, 2 deselected (совпадение сдвигов 1 и 5 — 100 %, прочих — < 20 %)

## G2 — опора Т20л восстанавливает коэффициенты на синтетике, где RV^λ точно линейна по регрессорам
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st18_har.py -q -k koeff`
EXPECT: passed, 0 failed
EVIDENCE: 2 passed, 9 deselected (коэффициенты до 1e-9; ln F = ln RV до 1e-9 на внутренних строках)

## G3 — фильтр опоры: прогноз вне [min, max] цели обучения или не конечный → среднее цели; окно 5,5 года не видит старых строк; будущее не влияет
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st18_har.py tests/test_gl3v_xgbtik_st18_mutanty.py -q`
EXPECT: passed, 0 failed (мутанты: фильтр снят, окно снято, окно 6,5 года, будущее в обучении, сдвиг лага скачка — каждый ловится)
EVIDENCE: 21 passed (11 тестов опоры, 1 «исправленный код проходит все проверки», 9 мутантов пойманы: фильтр снят, степень 1/λ → λ, лаг 5 → лаг 1, окно 78 мес., окно перевёрнуто, окно снято, будущее в МНК, пол Т20ок вне окна, границы v0 вне окна)

## G4 — ячейки: «-0» = опора без деревьев; tune/final воспроизводятся независимым пересчётом; ключ кэша меняется при смене любого параметра ступени
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st18_cell.py tests/test_gl3v_xgbtik_st18_stages.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 15 passed (ячейки сверены с явными циклами numpy + МНК + xgboost напрямую: прогноз, коэффициенты, число строк окна, границы v0; ключ меняется при смене LAM, WINDOW_MONTHS, FLOOR_PCT (только Т20ок), matrix, code, grid, total_gain, бумаги)

## G5 — Т20ок при окне, охватывающем всё обучение, побитно равна T18gp12 (окно — единственное отличие)
CHECK: тест `test_ok_bez_okna_ravna_t18gp` в `tests/test_gl3v_xgbtik_st18_cell.py`
EXPECT: passed
EVIDENCE: 1 passed, 10 deselected (T20ok_0 = T18gp_0 и T20ok_5 = T18gp12_5 по yhat, s2_tr, s2_val, остаткам, кривой, точке, коэффициентам, полу, границам)

## G6 — справки T20l_0 и T20ok_0 посчитаны (h5, h22, якоря 2017–2025, 17 бумаг = 306 ячеек каждая) и их dev-оценка записана в файл
CHECK: `python3 -m models_v2.gl3v.xgbtik.st18_ocenka --stupen T20l_0,T20ok_0` и `ls data/regen/gl3v/XGBTIK/cells/T20l_0 data/regen/gl3v/XGBTIK/cells/T20ok_0 | grep -c parquet`
EXPECT: файл `OCENKA_dev_L4.csv` содержит строки обеих ступеней по h5 и h22 × 11 форм; ячеек 306 + 306 = 612
EVIDENCE: «записано 44 строк в …/krug_7/OCENKA_dev_L4.csv» (2 ступени × 2 h × 11 форм); ячеек parquet — 306 в T20l_0 и 306 в T20ok_0 (по `ls | wc -l`, раздельно); оценка записана в 17:47, до запуска кривых

## G7 — кривые T20l_5 и итог T12_20l готовы (306 + 306 ячеек), dev-оценка записана
CHECK: `python3 -m models_v2.gl3v.xgbtik.st18_run --stupen T20l_5,T12_20l` затем `python3 -m models_v2.gl3v.xgbtik.st18_ocenka --stupen T20l_5,T12_20l`
EXPECT: «КОНЕЦ» без «ОШИБКА»; ячеек 306 у каждой; строки в OCENKA_dev_L4.csv
EVIDENCE: счёт запущен одной командой вместе с G8 (`--stupen T20l_5,T12_20l,T20ok_5,T12_20ok --workers 3`): «КОНЕЦ T12_20l 2022-2025», строк «ОШИБКА» 0; parquet 306 / 306 у T20l_5 и T12_20l; остатки 306 / 306; в файле по 22 строки на ступень × 2 ступени (h5, h22 × 11 форм)

## G8 — кривые T20ok_5 и итог T12_20ok готовы (306 + 306 ячеек), dev-оценка записана
CHECK: `python3 -m models_v2.gl3v.xgbtik.st18_run --stupen T20ok_5,T12_20ok` затем `python3 -m models_v2.gl3v.xgbtik.st18_ocenka --stupen T20ok_5,T12_20ok`
EXPECT: «КОНЕЦ» без «ОШИБКА»; ячеек 306 у каждой; строки в OCENKA_dev_L4.csv
EVIDENCE: «КОНЕЦ T12_20ok 2022-2025», «КОНЕЦ» (19:03:33, всего 1,24 ч); ошибок 0; parquet 306 / 306 у T20ok_5 и T12_20ok; остатки 306 / 306; оценка: «записано 88 строк» (4 ступени × 22); файл — 132 строки (6 ступеней)

## G9 — реестр `st18_stages.py` в виде `st14_stages.py` (ST18, CHAINS, ORDER, register, key, make_ctx)
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st18_stages.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 4 passed (реестр, цепочки, порядок «справки → Т20л → Т20ок», регистрация в `consts.STAGES`, 14 входов деревьев, входы как у T18gp12_5, ключ)

## G10 — существующие файлы пакета и тесты не менялись; числа full и 2019 нигде не напечатаны и не записаны; в OCENKA_dev_L4.csv нет строк 2019
CHECK: `git status --short models_v2 tests | grep -v st18`; `grep -c 2019 docs/plany/xgb/tik/krug_7/OCENKA_dev_L4.csv`
EXPECT: пусто; 0
EVIDENCE: изменённых (M) отслеживаемых файлов в `models_v2`, `tests` нет; новые файлы чужих листов (`st15_*`, `st16_*`, `st17_*` и их тесты) — не мои; `grep -c 2019` → 0. Печатались только dev-числа (оценка ограничена t⁺ ≤ 31.12.2021; ячейки якорей ≥ 2022 не открывались)

## G11 — прежние тесты xgbtik зелёные (регрессия)
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st12_*.py tests/test_gl3v_xgbtik_st13_*.py tests/test_gl3v_xgbtik_st14_*.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 190 passed in 77.96s (команда уточнена: `pytest tests -k …` падает при сборе каталога на 10 прежних файлах без данных, не связано с листом — см. ZHURNAL_L4, отступление 5); итог после правок: все 40 тестов st18 — 40 passed

## G12 — запись в ZHURNAL_L4.md (что сделано, команды, отступления, ответ про столбцы скачков)
CHECK: `test -s docs/plany/xgb/tik/krug_7/ZHURNAL_L4.md`
EXPECT: файл непуст
EVIDENCE: файл записан (код возврата 0)

## ABANDON

(нет)

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0
