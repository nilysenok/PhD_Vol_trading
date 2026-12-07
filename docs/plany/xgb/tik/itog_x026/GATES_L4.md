# Гейты листа ИТ-Л4 — описание модели для раздела 2.2 (08.12.2026)

Владение: `models_v2/gl3v/xgbtik/st40_*.py`, `tests/test_gl3v_xgbtik_st40_*.py`, `docs/plany/xgb/tik/itog_x026/{GATES_L4.md,ZHURNAL_L4.md,OPISANIE_2_2.md,GIPERPARAMETRY.md,GIPERPARAMETRY.csv}`.
Запуск из корня копии `PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=1`. Ограничение: никакие данные позже 27.02.2026 не читаются (читаются только csv/md/json мет ячеек и код как текст). Ручных гейтов нет.

## G1 — сборка и побайтная сверка
- CHECK: `python3 -m models_v2.gl3v.xgbtik.st40_run --write && python3 -m models_v2.gl3v.xgbtik.st40_run --check`
- EXPECT: `3 из 3 файлов совпали побитно`, код возврата 0
- EVIDENCE: `3 из 3 файлов совпали побитно`, rc=0 (08.12, после последней правки кода)

## G2 — состав описания: шесть разделов, оговорки, приложения
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st40_sostav.py`
- EXPECT: все тесты passed (разделы 1–6 в заданном порядке; приложения А и Б; шесть обязательных оговорок; нет имён ступеней вне скобок и приложения)
- EVIDENCE: `10 passed in 0.54s`

## G3 — числа текста совпадают с csv-источниками; мутант «число вписано руками» пойман
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st40_chisla.py`
- EXPECT: passed: независимый пересчёт чисел из csv находит их в тексте; подмена источника меняет текст; число, вписанное руками и расходящееся с источником, ловит `st40_check.numbers`
- EVIDENCE: `11 passed in 0.80s` (мутанты: число в таблице, запас, p-значение, число пар, сборщик с вписанным числом)

## G4 — версия берётся из `VYBOR_K11.csv`, в код не вписана
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st40_versiya.py`
- EXPECT: passed: имена ступеней не встречаются в `st40_*.py`; подмена `VYBOR_K11.csv` во временном каталоге меняет текст и таблицу гиперпараметров
- EVIDENCE: `7 passed in 0.46s`

## G5 — таблица гиперпараметров из меты ячеек: 27 пар (h, якорь), пары внутри диапазонов таблицы 2.6
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st40_giperparametry.py`
- EXPECT: passed: 27 строк csv; значения равны мете; «внутри» считается кодом по `consts.RANGES`; синтетическая ячейка вне диапазона даёт «нет»; точка равна строке файла сетки
- EVIDENCE: `11 passed in 0.77s`; реальные данные: внутри диапазонов 27 из 27, точка сетки 32

## G6 — каждое утверждение об устройстве со ссылкой на файл:строка, ссылки разрешаются
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st40_ssylki.py`
- EXPECT: passed: каждая ссылка [n] есть в приложении А; строка `файл:строка` содержит искомый фрагмент; неоднозначный фрагмент даёт ValueError
- EVIDENCE: `8 passed in 0.47s`

## G7 — таблицы не шире 60 знаков
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st40_sostav.py -k wide`
- EXPECT: passed; строк таблиц шире 60 знаков в трёх файлах нет
- EVIDENCE: `2 passed, 8 deselected in 0.45s`

## G8 — формы T2v и T2a описаны по коду
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st40_sostav.py -k forms`
- EXPECT: passed: в тексте обе формулы; строки кода, на которые ссылается текст, содержат `/ 2` (T2a: s2_tr, T2v: s2_v)
- EVIDENCE: `1 passed, 9 deselected in 0.44s`

## G9 — существующие файлы пакета, тесты и POPYTKI.csv не изменены
- CHECK: `git status --short -- models_v2 tests docs/plany/xgb/tik/POPYTKI.csv | grep -v "st40_" ; shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv`
- EXPECT: нет строк кроме файлов `st40_*`; sha256 `7356b920ef31b5f2…`
- EVIDENCE: sha256 `7356b920ef31b5f253ef6f9d66115c4530ebee61fd8acd60ed1d70400cde6d46` совпал. Других строк три группы, все ИТ-Л5, не мои: `M tests/test_gl3v_xgbtik_sravn_k7_version.py`, `M tests/test_gl3v_xgbtik_tabl_k7_real.py`, `?? st41_manifest.py`, `?? test_..._st41_formy.py`, `?? test_..._st41_manifest.py`. Моих правок существующих файлов нет.

## G10 — полный прогон тестов пакета
- CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > docs/plany/xgb/tik/itog_x026/pytest_L4.txt 2>&1; tail -3 docs/plany/xgb/tik/itog_x026/pytest_L4.txt`
- EXPECT: красные только из известных пяти (`sravn_k7_version` ×3, `tabl_k7_real`, `tabl_real`) и из незаконченной работы ИТ-Л5; все `st40` зелёные
- EVIDENCE: `1848 passed in 417.65s (0:06:57)` — красных нет (известные пять уже поправлены правкой ИТ-Л5 в рабочей копии; я их не трогал)

## G11 — файлы кода ≤ 500 строк, компиляция
- CHECK: `wc -l models_v2/gl3v/xgbtik/st40_*.py tests/test_gl3v_xgbtik_st40_*.py; python3 -m py_compile models_v2/gl3v/xgbtik/st40_*.py`
- EXPECT: каждый файл ≤ 500 строк; код возврата 0
- EVIDENCE: наибольший файл — `st40_text.py` 178 строк; остальные 46–156; `py_compile` rc=0 (`compiled`)

Реестр: закрыто 11 из 11.
