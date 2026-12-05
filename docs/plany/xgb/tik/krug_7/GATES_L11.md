# GATES — круг 7, лист Л11 (описание модели для 2.2.3 и таблица гиперпараметров по горизонтам), 05.12.2026

Владение: `models_v2/gl3v/xgbtik/tabl_*.py`, `tests/test_gl3v_xgbtik_tabl_k7_*.py`, `docs/plany/xgb/tik/tabl/*`, `docs/plany/xgb/tik/gl3/OPISANIE_2_2_3.md`, этот файл и `ZHURNAL_L11.md`.
Отличие от «Общего»: модули `tabl_*.py` менять можно. Числа full и 2019 лист не считает и не открывает; описание и таблица — из меты ячеек и кода (строка о справке без деревьев читает
готовые dev и full из `krug_7/VYBOR.csv` и `krug_7/STUPENI.csv`, ничего не пересчитывает).
Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=1`, `python3`. Гейты записаны до первой правки; EVIDENCE — после.

## G1 — версии по горизонтам читаются из двух файлов VYBOR (h1 — картина А из `svodka/VYBOR.csv`, h5 и h22 — `krug_7/VYBOR.csv`), в код не зашиты
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_tabl_k7_versii.py`
EXPECT: все тесты passed; среди них мутанты «h1 из krug_7», «картина Б вместо А», «статус не проверяется», «версия в константе» ловятся
EVIDENCE: 8 passed in 1.22s (4 теста + 4 мутанта; каждый мутант: сценарий проходит на пакете и падает на копии)

## G2 — таблица гиперпараметров: значения по трём горизонтам берутся из ячеек выбранных версий (h22 `T19u25` — из ячеек источника `T12_18gp12` с проверкой, что мета `T19u25` совпадает с источником; h5 `T12_20v100` — точка 32, выбранное число деревьев)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_tabl_k7_tablica.py`
EXPECT: passed; известный ответ на синтетике (разные значения у трёх версий); расхождение меты `T19u25` с источником — ValueError; у h5 число моделей = число якорей, а не бумаг × якорей
EVIDENCE: 15 passed in 3.31s (10 тестов + 5 мутантов: точка из `point`, ключ источника не сверяется, модели группы = бумаги × якоря, расхождение общей части не замечается, статистики h1 на все горизонты)

## G3 — проверка «внутри диапазонов таблицы 2.6» по каждой паре (h, якорь), 27 пар, независимым пересчётом по json реальных ячеек трёх выбранных версий
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_tabl_k7_real.py`
EXPECT: passed (не skipped); «27 из 27» совпадает с независимым подсчётом; значение вне диапазона на (h22, 2020) даёт «нет (26 из 27)» (синтетика, `test_value_outside_range_in_one_pair_is_named` в G2)
EVIDENCE: 6 passed in 1.24s (не skipped: ячейки и файлы выбора есть); в `TABL_GIPERPARAMETRY_TIK.md`: «Все значения внутри диапазонов таблицы 2.6: да (27 из 27 пар (h, якорь)…»

## G4 — описание модели `OPISANIE_2_2_3.md`: общая часть и отличия по горизонтам, числа из меты ячеек, фраза о вечерней сессии, прямая строка о h22 (доля 0,25; справка без деревьев лучше на dev и full — сравнение строится кодом по `krug_7/STUPENI.csv`), gamma и прочее «как есть»
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_tabl_k7_opisanie.py`
EXPECT: passed; в тексте нет внутренних кличек ступеней вне скобок первого упоминания и приложения; строка о h22 меняется на противоположную, если справка хуже (тест и мутант знака)
EVIDENCE: 12 passed in 2.13s (9 тестов + 3 мутанта: знак сравнения, строка о справке для h1, гиперпараметры якорей не различаются)

## G5 — каждое утверждение описания имеет ссылку файл:строка в приложении; ссылки пересчитываются кодом (строка находится по фрагменту в файле), не вписаны руками; чего по коду установить нельзя — названо в разделе 5
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_tabl_k7_ssylki.py`
EXPECT: passed; все ссылки приложения указывают на существующую строку, где есть названный фрагмент; смещение строки и неоднозначный фрагмент в мутантах ловятся
EVIDENCE: 6 passed in 0.53s (4 теста + 2 мутанта: номер на единицу меньше, неоднозначный фрагмент принят); в приложении А собранного файла — 73 ссылки (`grep -c '^| [0-9]' ` по приложению)

## G6 — `tabl_run --write` собирает файлы проекта по новым версиям; `--check` сверяет без записи
CHECK: `OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.tabl_run --write && OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.tabl_run --check`
EXPECT: «записано … файлов» и затем «совпадает (… файлов)», код 0
EVIDENCE: «записано 6 файлов: версии h1: T12_18gp12 · T2c30, h5: T12_20v100 · T2c30, h22: T19u25 · T2a» (код 0); «совпадает (6 файлов): версии h1: T12_18gp12 · T2c30, h5: T12_20v100 · T2c30, h22: T19u25 · T2a» (код 0); повторный `--check` после полного прогона тестов — то же, код 0

## G7 — прежние тесты `tabl` зелёные и не менялись; общий реестр пакета новыми тестами не меняется
CHECK: `git status --short tests/ | grep tabl; python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_tabl_*.py`
EXPECT: в git status нет изменённых (M) прежних файлов tests/*tabl*; все passed; новые тесты не вызывают `register()` и не пишут `consts.STAGES` / `N_BY_KIND`
EVIDENCE: git status — только `??` у новых `tabl_k7_*` (ни одного `M` у прежних tabl-тестов); 129 passed in 21.77s; `register` в новых тестах — только слово в docstring помощника; код `tabl_*` реестры не трогает (импортирует словари `ST14`, `ST15`, `ST20` на чтение)

## G8 — сканер исходников `tabl_*.py` (нет чисел результатов в тексте генератора) проходит с новыми модулями
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_tabl_skaner.py`
EXPECT: passed
EVIDENCE: 5 passed in 0.57s (первый запуск нашёл два нарушения — «0,30» и «X-021» в строках; исправлено: ссылка на форму по словарю `FORM_REF`, блок — константа `BLOCK` в `tabl_cfg.py`)

## G9 — файлы ≤ 500 строк, функции ≤ 40 строк в новом коде; py_compile
CHECK: `wc -l models_v2/gl3v/xgbtik/tabl_*.py | sort -n | tail -3; python3 -m py_compile models_v2/gl3v/xgbtik/tabl_*.py`
EXPECT: максимум < 500; без ошибок
EVIDENCE: наибольший новый файл `tabl_opis.py` 212 строк, `tabl_k7_md.py` 149, `tabl_k7.py` 127; py_compile ok; функций длиннее 40 строк в новых модулях и тестах нет (проверка AST)

## G10 — полный прогон тестов пакета
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > data/regen/gl3v/XGBTIK/logs/l11_full_tests.log 2>&1; tail -5 data/regen/gl3v/XGBTIK/logs/l11_full_tests.log`
EXPECT: failed 0; если красные — только из-за файлов листа Л10 в работе, они названы
EVIDENCE: «1131 passed in 249.21s (0:04:09)», failed 0 (строки «DLASCL … illegal value» в логе — предупреждения LAPACK прежних тестов, не падения); лог `data/regen/gl3v/XGBTIK/logs/l11_full_tests.log`

## G11 — запись в `ZHURNAL_L11.md`
CHECK: `test -s docs/plany/xgb/tik/krug_7/ZHURNAL_L11.md && grep -c "" docs/plany/xgb/tik/krug_7/ZHURNAL_L11.md`
EXPECT: файл есть, не пуст
EVIDENCE: файл записан (см. ниже в журнале: что сделано, команды, отступления)

## ABANDON
(нет)

## Реестр
закрыто 11 из 11; ABANDON: 0; pending: 0
