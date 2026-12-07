# GATES — К11-Л1: восемь опор круга 11 (семь новых рядов и справка `st`), 07.12.2026

Основа: `zadaniya/KRUG_11.md` (лист К11-Л1), `KARTOCHKA_K11.md` п. 2, `zadaniya/KRUG_8.md` («Общее»), `.claude/rules/polnota.md`. Команды — из корня копии, `OMP_NUM_THREADS=1`.
Новый код: `st34_reg.py` (чистые функции: ограничение скачка, общие наклоны), `st34_engine.py` (якоря, графики k/g/m), `st34_ryad.py` (ряды, загрузчик, команды, Д1), `st34_dev.py` (таблица dev).
Тесты: `tests/test_gl3v_xgbtik_st34_{znanie,obshchie,budushchee,api}.py`. Базовый отпечаток до работы: `POPYTKI.csv` sha256 `c403fe83a7a7ecf1…` (измерен 07.12 до первой правки; файл меняет не этот лист).

## G1 — известный ответ: на строках, где ни один скачок не превышает обучающего максимума, `lpc62g`/`lpc62k`/`lpceg`/`l0c62g` побитно равны `lp62g`/`lp62k`/`lpeg`/`l062g` круга 10 (синтетика и боевая панель); число отличающихся строк по годам — в журнал
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st34_znanie.py -k "bitwise_equals_k10"`; `python3 -m models_v2.gl3v.xgbtik.st34_ryad --sverka`
EXPECT: passed; код 0 (отличие только у ограниченных строк)
EVIDENCE: код 0; 13 passed (4 пары × h1, h5, h22 на синтетике + боевая панель); `--sverka` код 0, счёт по годам — в `ZHURNAL_L1.md`

## G2 — известный ответ: синтетика с точными коэффициентами восстановлена (семь опор); регрессор скачка выше обучающего максимума берётся на максимуме
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st34_znanie.py -k "coef or clip"`
EXPECT: passed
EVIDENCE: код 0; 26 passed (семь опор — коэффициенты и прогноз до 1e-6; пять опор — строка выше максимума прогнозируется на максимуме, ≥ 5 строк; обучающие пары не меняются)

## G3 — график m: пары с целью, закрытой до 1-го числа месяца, окно 62 мес. от этого числа (по литералам дат); в январе `lpc62m` и `lxc62m` равны `lpc62g` и `lxc62g` побитно (синтетика и боевая панель)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st34_obshchie.py -k "month or january"`
EXPECT: passed
EVIDENCE: код 0; 3 passed (январь на синтетике h1, h5, h22 и на боевой панели h5; число пар якоря 01.07.2021 по литералам дат)

## G4 — общие наклоны: восстановление при одинаковых наклонах и разных константах (G2, `lxc62g`/`lxc62m`); одна бумага = регрессия своей бумаги (побитно с `lpc62g`); бумага с числом пар < 100 не входит и опоры не имеет
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st34_obshchie.py -k "common or single_ticker or short_ticker"`
EXPECT: passed
EVIDENCE: код 0; 2 passed (одна бумага побитно, h1 и h22; DDD без опоры в 2021, остальные значения те же, что без неё); разные константы — в G2 (константы 0 и 0,4 восстановлены у `lxc62g`, `lxc62m`)

## G5 — «будущее не влияет»: цели с датой цели не раньше границы и порча всех данных с даты cut не меняют прежние строки (синтетика — все семь опор; боевая панель — `lpc62m`, `lxc62m`)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st34_budushchee.py`
EXPECT: passed
EVIDENCE: код 0; 41 passed (7 опор × 3 h цели + 7 × 2 h все данные; боевая панель h5, h22; непустота; мутанты и немутированный код)

## G6 — мутанты пойманы: (1) обучающий максимум скачка по всем данным; (2) ограничение применено и к обучающим парам; (3) общая регрессия берёт пары с целью после границы; (4) константа общая для всех бумаг; (5) граница месяца сдвинута вперёд; немутированный код проходит те же детекторы
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st34_budushchee.py tests/test_gl3v_xgbtik_st34_znanie.py -k "mutant or unmutated"`
EXPECT: passed
EVIDENCE: код 0; 6 passed: (1) `test_mutant_train_max_from_all_data_is_caught` (известный ответ; детектор «будущее» его не видит — максимум по всем данным ничего не ограничивает), (2) `test_mutant_clip_applied_to_training_pairs_is_caught` (обрезка обучающих скачков по 99-му процентилю; обрезка по максимуму тех же пар — тождество), (3)–(5) `test_mutant_common_regression…`, `test_mutant_one_constant…`, `test_mutant_month_boundary…` (сторож PitError и без сторожа), `test_unmutated_code_passes_the_same_detectors`

## G7 — ряды `lpc62k` и `lpc62g` (первыми), затем остальные пять записаны, sha256 рядом; `--check` побитно; загрузчик отказывает при порче; переадресация `st` и прежних имён на `st31_ryad`
CHECK: `python3 -m models_v2.gl3v.xgbtik.st34_ryad --write lpc62k lpc62g`; `… --write lpc62m l0c62g lxc62g lxc62m lpceg`; `… --check`; тесты `test_api_write_load_and_sha_guard`, `test_old_names_and_st_are_redirected_to_st31`
EXPECT: ok × 21 рядов по 50447 строк
EVIDENCE: код 0; `--write` — 21 ряд по 50447 строк (≈ 1 и ≈ 6 с); `--check` — `ok` × 21; `test_gl3v_xgbtik_st34_api.py` 5 passed (порча файла → ValueError, нет файла → FileNotFoundError, чужое имя → ValueError, `st`/`lp62g`/`l062k` — кадры круга 10)

## G8 — проверка сдвига (Д1) для семи новых рядов — первой строкой журнала
CHECK: `python3 -m models_v2.gl3v.xgbtik.st34_ryad --sdvig`
EXPECT: код 0, максимум не при s = +1
EVIDENCE: код 0; 21 строка «ok», максимум при s = 0 и по уровням, и по приращениям у всех (первая строка `ZHURNAL_L1.md`)

## G9 — таблица dev восьми опор `OPORY_K11_dev.csv/.md` (ширина ≤ 60 знаков — тест; K14 dev = 0,2928 / 0,3834 / 0,5216)
CHECK: `python3 -m models_v2.gl3v.xgbtik.st34_ryad --dev`; тест `test_dev_table_width_and_rows`
EXPECT: K14 совпадает с известными dev
EVIDENCE: код 0; «K14 совпадает с известными dev: True»; ширина `OPORY_K11_dev.md` — 54 знака; таблица выпущена сразу после сверки рядов (до полного прогона)

## G10 — не нарушено: `POPYTKI.csv` не менялся этим листом; существующие файлы пакета и тесты не менялись; полный прогон — только заявленные красные
CHECK: `shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv`; `git status --short models_v2 tests | grep -v "??"`; `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py)`
EXPECT: sha прежний; изменённых (не новых) файлов этого листа нет; 5 красных заявленных
EVIDENCE: sha `c403fe83a7a7ecf1…` до и после; изменённые не мной: `st30_pravilo.py`, `st30_report.py` (лист К11-Л3) — этим листом не тронуты; полный прогон 583 с: 1687 passed, 5 failed (`sravn_k7_version` ×3, `tabl_k7_real`, `tabl_real` — заявленные), красных из-за листов К11-Л2/Л3 нет
