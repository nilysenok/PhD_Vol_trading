# GATES — лист ЗК-Л1 (строки сравнения, таблица «K14, опора без деревьев, версия», даты запрета по выходным), 08.12.2026

Статус: разработка; отложенная выборка не открывается, данные после 27.02.2026 не читаются; `POPYTKI.csv` (sha256 `7356b920ef31b5f2…`, 1876 попыток) не меняется; версия — из `krug_11/VYBOR_K11.csv` (sha256 `56288b99f351f2c8…`), не меняется. Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `PYTHONPATH=. OMP_NUM_THREADS=1`. Гейты записаны до первой правки кода; EVIDENCE — вывод после выполнения (08.12.2026).

## G1 — «K14, опора без деревьев, версия»: числа таблицы совпали с `itog_x026/VKLAD.csv`
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st42_tri.py`
EXPECT: passed; М17 full А / без 2022 / 2019 / dev, шаг в % и p_NW, p_пр шагов опора→K14 и версия→опора — до 6 знаков как в VKLAD.csv
EVIDENCE: `6 passed in 5.91s` (в том числе `test_real_numbers_equal_vklad`: все уровни и шаги, опора* на h22 — равны VKLAD.csv)

## G2 — чтение Б таблицы согласовано с независимыми файлами
CHECK: тот же файл тестов (`-k full_b`): М17 full Б версии = `VYBOR_K11.csv`; К14 и версия Б = `SRAVNENIE_K14.csv` (окно fullB); опора Б = `STUPENI_K11.csv` (строка опоры, форма версии)
EXPECT: passed, совпадение до 6 знаков
EVIDENCE: `2 passed, 4 deselected in 3.61s` (`test_full_b_drops_rows_with_target_in_2026_and_bez2022_drops_2022`, `test_real_full_b_against_independent_files`)

## G3 — строка (а): опора только из частей K14 (`l0c62g`) — 5 целей из 8, выбор по dev
CHECK: `pytest tests/test_gl3v_xgbtik_st42_stroki.py -k "l0c62g"`
EXPECT: passed; пары выбраны правилом карточки круга 11 (`st36_pravilo.by_opora`, по dev внутри опоры); взято 5 из 8; не взяты h1 full и 2019, h5 2019
EVIDENCE: `1 passed, 9 deselected in 0.92s`; пары `T28l0c62gb50·T2v`, `T28l0c62gv25·T2a` (h5, h22); итог `{'n': 5, 'total': 8, 'failed': ['h1 full', 'h1 2019', 'h5 2019']}`

## G4 — строка (б): опора по каждой бумаге отдельно (`lpc62g`) — 7 целей из 8
CHECK: `pytest tests/test_gl3v_xgbtik_st42_stroki.py -k "lpc62g"`
EXPECT: passed; 7 из 8; h1 не проходит (2019)
EVIDENCE: `1 passed, 9 deselected in 0.93s`; пары `T28lpc62gb25·T2v`, `T28lpc62gv25·T2c45`, `T28lpc62gv25·T2v`; итог `{'n': 7, 'total': 8, 'failed': ['h1 2019']}`

## G5 — строка (в): прежняя версия на честной опоре `st` и «как была»
CHECK: `pytest tests/test_gl3v_xgbtik_st42_stroki.py -k "staraya"`
EXPECT: passed; честная — `T12_27st12 · T2c30` (h1), `T12_27stv100 · T2c30` (h5), `T12_27stv100 · T2a` (h22); все пары в `POPYTKI.csv`; «как была» = `STARAYA_OPORA_DVA_CHTENIYA.csv` (П1–П3)
EVIDENCE: `2 passed, 8 deselected in 0.94s`; взято: честно 4 из 8, как была 8 из 8, `st` без деревьев 6 из 8

## G6 — ни одна строка не выбрана по full или 2019; новых пар нет
CHECK: `pytest tests/test_gl3v_xgbtik_st42_stroki.py -k "mutant or opened or popytki"`
EXPECT: passed; мутант «выбор по full» даёт иной ответ и пойман; все пары таблиц в `POPYTKI.csv` (`check_opened`); sha256 `POPYTKI.csv` и 1876 попыток прежние
EVIDENCE: `3 passed, 7 deselected in 1.13s`; `shasum -a 256 POPYTKI.csv` = `7356b920ef31b5f253ef6f9d66115c4530ebee61…`, `VYBOR_K11.csv` = `56288b99f351f2c857a4978914d73097a7bc7e79…`

## G7 — запрет по выходным: даты, строки, горизонты, сверка
CHECK: `pytest tests/test_gl3v_xgbtik_st42_vyhodnye.py`
EXPECT: passed; 1201 строка на горизонт = `repl` рядов `ryady_x026` = сумма `n_test_weekend` ячеек версии; даты, число бумаг и год по дате прогноза; пометка «рабочая суббота (перенос)» по календарю `data/calendar/torgovye_dni_moex.csv`
EVIDENCE: `8 passed in 5.99s`; 72 даты, 1201 строка на h1, h5, h22; семь рабочих суббот (2018: 3, 2021: 1, 2024: 3), 65 дат 2025 года

## G8 — мутанты ловятся: «выбор по full», «день недели по дате цели», «опора в другой форме»
CHECK: `pytest tests/test_gl3v_xgbtik_st42_*.py -k mutant`
EXPECT: passed (каждый мутант даёт иной ответ, чем известный)
EVIDENCE: `5 passed, 19 deselected in 4.51s` (выбор по full — синтетика и боевые файлы; день недели по дате цели — синтетика и h22; опора в форме T2c15)

## G9 — `st42_run --write` / `--check` побайтно, таблицы не шире 60 знаков
CHECK: `python3 -m models_v2.gl3v.xgbtik.st42_run --write && python3 -m models_v2.gl3v.xgbtik.st42_run --check`
EXPECT: «6 из 6 файлов совпали побитно», код 0
EVIDENCE: `6 из 6 файлов совпали побитно`, rc=0 (ширину блоков проверяет `build()` — иначе ValueError; тест `test_tables_not_wider_than_60_and_no_k14_for_opora`)

## G10 — совместный прогон тестов пакета
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > <файл>`
EXPECT: красных нет (кроме названных как относящиеся к листу ЗК-Л2)
EVIDENCE: `1872 passed in 500.97s (0:08:20)` (1848 до работы + 24 новых; список файлов взят до появления тестов `st43_*` листа ЗК-Л2; красных нет)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
