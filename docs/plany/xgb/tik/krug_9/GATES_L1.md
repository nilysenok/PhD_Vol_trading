# GATES — К9-Л1: опоры g и m из частей K14, 07.12.2026

Основа: `zadaniya/KRUG_9.md` (лист К9-Л1), `KARTOCHKA_K9.md` п. 2, `.claude/rules/polnota.md`. Команды — из корня копии, `OMP_NUM_THREADS=1`.
Новый код: `st28_engine.py` (общий движок якорей), `st28_ryad.py` (ряды, загрузчик, команды), `st28_sverka.py` (Д1, dev-таблица). Тесты: `tests/test_gl3v_xgbtik_st28_*.py`, `tests/test_gl3v_xgbtik_st25_dop.py`.
Базовые отпечатки до работы: POPYTKI.csv sha256 `7a49348a07c5bdf8…`; `git status --short` HAR-J — sha256 `b83bf34947d59226…`.

## G1 — известный ответ (б): движок с границей «дата пары ≤ 31.12.(y−2)» и ранним стартом даёт ряд p1 побитно (синтетика и боевая панель)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st28_znanie.py -k "p1"`
EXPECT: passed
EVIDENCE: код 0; 2 passed (test_p1_engine_equals_st25_synthetic_bitwise, test_p1_engine_equals_saved_series_real_panel; h1, h5, h22, assert_frame_equal check_exact)

## G2 — известный ответ (а): синтетика с известными коэффициентами (g и m восстанавливают коэффициенты и прогноз)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st28_znanie.py -k "coef"`
EXPECT: passed
EVIDENCE: код 0; 2 passed (g, m; коэффициенты якорей и прогноз до 1e-6)

## G3 — известный ответ (в): ряд m в январе года y равен ряду g года y побитно (синтетика и боевая панель)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st28_znanie.py -k "january"`
EXPECT: passed
EVIDENCE: код 0; 2 passed (синтетика; боевая панель h1, h5, h22). Побитность потребовала блоков прогноза по месяцам (BLAS округляет по-разному при разном числе строк) — ZHURNAL_L1.md

## G4 — «только по данным до даты прогноза» для g и m: синтетика и боевая панель
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st28_budushchee.py`
EXPECT: passed (включая боевую панель)
EVIDENCE: код 0; 16 passed in 11.02s (6 цели-только, 6 все данные, боевая панель g и m h5, h22, непустота)

## G5 — мутанты пойманы: «граница месяца на месяц вперёд», «отбор по дате пары, а не цели», «границы фильтра по всем данным»; немутированный код проходит те же детекторы
CHECK: тот же файл, тесты `test_mutant_*`, `test_unmutated_*`
EXPECT: passed
EVIDENCE: в том же прогоне 16 passed: три test_mutant_* и test_unmutated_code_passes_the_same_detectors (отбор по дате пары ловится сторожем PitError и, без сторожа, тестом)

## G6 — ряды g и m (h1, h5, h22) записаны с sha256, `--check` — побитная сверка; загрузчик отказывает при порче файла
CHECK: `python3 -m models_v2.gl3v.xgbtik.st28_ryad --write && python3 -m models_v2.gl3v.xgbtik.st28_ryad --check`; тест `test_api_write_load_and_sha_guard`
EXPECT: ok для 6 рядов, по 50447 строк
EVIDENCE: код 0; ok g h1/h5/h22 (7db05a8e…, 033878c8…, 1611a5cb…), m h1/h5/h22 (c11a74e4…, ef8bc960…, 2cf184b5…), по 50447 строк; тест api passed (порча файла → ValueError)

## G7 — проверка сдвига (Д1) для g и m: первая строка `ZHURNAL_L1.md`
CHECK: `python3 -m models_v2.gl3v.xgbtik.st28_ryad --sdvig`; `head -1 docs/plany/xgb/tik/krug_9/ZHURNAL_L1.md`
EXPECT: максимум не при s = +1 и при s = 0 по уровням либо приращениям (критерий круга 8)
EVIDENCE: код 0; шесть строк «-> ok»: уровни h1, h5 макс s=0, h22 макс s=−2; приращения у всех шести макс s=0; первая строка журнала — запись проверки

## G8 — OPORY_dev.csv/.md: М17 dev k, g, m, отношения к k, среднее, строка «для деревьев выбрана»; k = 0,2928 / 0,3834 / 0,5216; ширина ≤ 60; только годы ≤ 2021
CHECK: `python3 -m models_v2.gl3v.xgbtik.st28_ryad --dev`; тест `test_dev_table_width_and_no_late_years`
EXPECT: k совпадает с известными до 4 знаков; тест passed
EVIDENCE: код 0; k 0.2928 / 0.3834 / 0.5216 (True); g 0.2895 / 0.3778 / 0.5203; m 0.2916 / 0.3840 / 0.5240; g/k среднее 0.9905, m/k 1.0007; выбрана g; самая длинная строка md — 60 знаков; тест passed

## G9 — дополнительные тесты к st25: убрана охрана check_panel из load_panel и перепутан знак QLIKE в sverka.m17 — оба мутанта пойманы
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st25_dop.py`
EXPECT: passed
EVIDENCE: код 0; 4 passed in 0.44s

## G10 — прогон всех тестов пакета: красных — только заявленные 5 и чужие листов Л2/Л3
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py)` (вывод в файл сессии; УТОЧНЕНИЕ: исходная запись CHECK содержала ошибочную вставку)
EXPECT: красные — только перечисленные
EVIDENCE: 6 failed, 1299 passed in 334.65s: 5 заявленных (sravn_k7_version ×3, tabl_k7_real, tabl_real) + st14_reestr::test_newest_wrapper_registry… (st30_otchet листа К9-Л3 без st30_register_all — чужое, не чинил). Мои файлы — все passed

## G11 — файлы: ≤ 500 строк, существующие st25 и тесты не изменены, POPYTKI.csv не тронут, копия HAR-J не тронута
CHECK: `git status --short | grep -v '^??'`; `shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv`; `git -C …_gl3v_harj status --short | shasum -a 256`; `wc -l`
EXPECT: tracked-изменений нет сверх исходных; sha256 до и после равны
EVIDENCE: tracked — только ` M docs/plany/xgb/ZHURNAL.md` (до работы); POPYTKI 7a49348a… и HAR-J b83bf349… без изменений; st28_engine 114, st28_ryad 95, st28_sverka 97, тесты 158 / 112 / 89 строк

## G12 — журнал: проверка сдвига первой строкой, API загрузчика, отступления
CHECK: `head -c 80 docs/plany/xgb/tik/krug_9/ZHURNAL_L1.md; grep -n "^## API" docs/plany/xgb/tik/krug_9/ZHURNAL_L1.md`
EXPECT: обе команды непусты
EVIDENCE: первая строка «**Проверка сдвига (Д1), опоры g и m…»; раздел «## API для листа К9-Л2» найден

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0
