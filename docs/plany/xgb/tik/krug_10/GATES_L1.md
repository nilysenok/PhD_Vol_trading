# GATES — К10-Л1: 13 опор в логарифмической связи из частей K14, 07.12.2026

Основа: `zadaniya/KRUG_10.md` (лист К10-Л1), `KARTOCHKA_K10.md` п. 2–4, `.claude/rules/polnota.md`. Команды — из корня копии, `OMP_NUM_THREADS=1`.
Новый код: `st31_reg.py` (чистые функции регрессии), `st31_engine.py` (якоря), `st31_ryad.py` (ряды, загрузчик, команды, Д1), `st31_st.py` (справка st, сверка с `T18gp_0`), `st31_dev.py` (таблица dev).
Тесты: `tests/test_gl3v_xgbtik_st31_*.py`. Базовые отпечатки до работы: POPYTKI.csv sha256 `abeb36b2cf9b6521…` (измерен 07.12 до первой правки).

## G1 — известный ответ: синтетика с известными коэффициентами (варианты 0 и s, графики k и g, окна 62 и e): коэффициенты и прогноз восстановлены
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st31_znanie.py -k "coef"`
EXPECT: passed
EVIDENCE: код 0; 8 passed (варианты 0 и s × окно 62 и e × график k и g; коэффициенты якорей и прогноз до 1e-6); мутант «скачок под логарифмом» пойман (test_mutant_jump_under_log_instead_of_power_is_caught)

## G2 — известный ответ: правила порога 100 пар, границ прогноза (1,25 в шкале RV), замены средним, пола и границ v0 на малых примерах
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st31_znanie.py -k "bounds or floor or threshold or empty"`
EXPECT: passed
EVIDENCE: код 0; границы (1,3·max внутри, 1,5·max вне, нижняя, nan, неполное окно), v0 ограничен, пол (ручной МНК), порог 99/100, пустая лента, календарь окна (5 случаев) — все passed (весь файл znanie: 25 passed)

## G3 — «будущее не влияет» (синтетика, все 12 опор и st; боевая панель — `lp62g` и `st`)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st31_budushchee.py`
EXPECT: passed
EVIDENCE: код 0; файл budushchee — 72 passed (13 рядов × 3 h цели-только, 13 × 2 h все данные на синтетике; боевая панель lp62g и st, h5 и h22; непустота)

## G4 — мутанты пойманы: скачок под логарифмом; верхняя граница без 1,25; границы v0 по всем данным; пол по всем данным; окно от даты прогноза; график g с целями года y; немутированный код проходит те же детекторы
CHECK: тот же файл `budushchee` и `znanie`, тесты `test_mutant_*`, `test_unmutated_*`
EXPECT: passed
EVIDENCE: код 0; два файла вместе: 97 passed in 11.43s (мутанты: скачок под логарифмом, верхняя граница без 1,25, окно от даты прогноза, пол по всем данным, границы v0 по всем данным ×2 опоры, график g с целями года y — сторож PitError и без сторожа; немутированный код проходит). Исправлено по ходу: первая версия теста «границы v0 по всем данным» через порчу будущего мутанта НЕ ловила (границы по всем данным ничего не ограничивают ни в одной копии) — заменена известным ответом (строка вне границ прогнозируется при v0 на границе)

## G5 — ряды 12 опор и st (h1, h5, h22) записаны, sha256 рядом; `--check` — побитно; загрузчик отказывает при порче файла
CHECK: `python3 -m models_v2.gl3v.xgbtik.st31_ryad --write && python3 -m models_v2.gl3v.xgbtik.st31_ryad --check`; тест `test_api_write_load_and_sha_guard`
EXPECT: ok для 39 рядов по 50447 строк
EVIDENCE: код 0; `--write` — 39 рядов по 50447 строк (≈ 4 с); `--check` — `ok` × 39 (повторён после полного прогона тестов); тест test_api_write_load_and_sha_guard passed (порча файла → ValueError, чужой вариант → ValueError, нет файла → FileNotFoundError)

## G6 — справка st: на строках года Y (якоря 2017–2021) совпадает с опорой ячейки `T18gp_0` якоря Y до 1e-10
CHECK: `python3 -m models_v2.gl3v.xgbtik.st31_ryad --st-sverka`
EXPECT: макс. расхождение ≤ 1e-10 по h1, h5, h22 (расхождение — разбор до причины)
EVIDENCE: код 0; h1, h5, h22: ячеек 85, строк 21471, макс. расхождение 0.000e+00 -> ok; тест со сдвигом 1e-6 (test_st_sverka_detects_a_shifted_row) ловится

## G7 — проверка сдвига (Д1) для 13 рядов: первая строка `ZHURNAL_L1.md`
CHECK: `python3 -m models_v2.gl3v.xgbtik.st31_ryad --sdvig`; `head -1 docs/plany/xgb/tik/krug_10/ZHURNAL_L1.md`
EXPECT: максимум не при s = +1 и при s = 0 по уровням либо приращениям — у всех 39 рядов
EVIDENCE: код 0; 39 строк «-> ok»: и по уровням, и по приращениям максимум при s = 0 у всех 39; первая строка ZHURNAL_L1.md — запись проверки

## G8 — OPORY_K10_dev.csv/.md: 13 опор, лучшая форма и «как есть», отношения к K14, среднее, строка «для деревьев выбрана» (из шести с окном 62); K14 = 0,2928 / 0,3834 / 0,5216; ширина ≤ 60; годы ≤ 2021
CHECK: `python3 -m models_v2.gl3v.xgbtik.st31_ryad --dev`; тест `test_dev_table_width_and_no_late_years`
EXPECT: K14 совпадает с известными до 4 знаков; тест passed
EVIDENCE: код 0; K14 0.2928 / 0.3834 / 0.5216 (True); выбрана lp62k (среднее 0.9659); самая длинная строка md — 60 знаков (python len); тест test_dev_table_width_and_no_late_years passed; годов ≥ 2022 в файлах нет (grep пуст)

## G9 — OPORY_K10_KAK_SDELANO.md (простыми словами, для владельца) и ZHURNAL_L1.md (API загрузчика)
CHECK: `test -s docs/plany/xgb/tik/krug_10/OPORY_K10_KAK_SDELANO.md && grep -c "load_opora" docs/plany/xgb/tik/krug_10/ZHURNAL_L1.md`
EXPECT: файл непуст; ≥ 1
EVIDENCE: файл непуст; grep -c load_opora ZHURNAL_L1.md ≥ 1 (раздел «API для листа К10-Л2»)

## G10 — прогон всех тестов пакета: красные — только заявленные (8 в шапке KRUG_10 до работы; чужие листов Л2/Л3 называются)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py)` (вывод в файл)
EXPECT: мои файлы — все passed
EVIDENCE: 5 failed, 1537 passed in 810.01s — красные только заявленные: sravn_k7_version ×3 (real_versions, chapter_3_files, sravnenie_matches_otchet), tabl_k7_real, tabl_real; стражи реестра (sravn_reestr, st14_reestr, st22_reestr) зелёные — их починил лист К10-Л3 к моменту прогона; мои 97 — passed. Вывод — файл сессии (scratchpad pytest_full.txt)

## G11 — ничего ≥ 2022 по новым опорам не напечатано (кроме самих рядов); POPYTKI.csv не тронут; существующие файлы и тесты не изменены; HAR-J не тронута
CHECK: `shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv`; `git status --short | grep -v '^??'`; `grep -nE "202[2-5]" docs/plany/xgb/tik/krug_10/OPORY_K10_dev.*`
EXPECT: sha равен записанному до работы `abeb36b2cf9b6521…` (858 попыток, как в шапке KRUG_10; `7a49348a…` из «Общего» — устарел); tracked-изменений нет сверх исходных; годов нет
EVIDENCE: ЧАСТИЧНО ИЗМЕНЕНО НЕ МНОЙ: в конце работы sha POPYTKI.csv = `7520f4cdb7b30f0e…`, tracked-изменения: POPYTKI.csv, PROSMOTRY.csv, sravn_data.py, st22_stages.py, st30_*.py — это работа параллельного листа К10-Л3 (открытие круга 9, регистрация пакетов); я командой открытия и этими файлами не пользовался. Мои tracked-изменения — нет (только новые файлы). HAR-J: `git status --short | shasum` = b83bf349… (как до работы по журналу К9). Годов ≥ 2022 в OPORY_K10_dev.* нет.
