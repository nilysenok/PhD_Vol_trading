# GATES — лист ЗК-Л2 (ряды и записка для гибрида; запись в журнал просмотров), 08.12.2026

Файл написан до первой правки кода; EVIDENCE заполнен по ходу. Статус: разработка; данные после 27.02.2026 не читались; `POPYTKI.csv` (1876 попыток, sha256 `7356b920ef31b5f2…`) не менялся; новых пар не открывалось — читались только ячейки версии `T28lxc62gv100` / `T28lxc62gv25` и опоры `T28lxc62g_0` (пары круга 11, уже открытые); ничего не выбиралось по full / 2019. Версия — только из `krug_11/VYBOR_K11.csv`. Ряды `ryady_x026/` не менялись.

## G1 — чистые функции ряда и потерь опоры без деревьев (`st43_ryad`) на синтетике с известным ответом; мутанты пойманы
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st43_ryad.py
EXPECT: зелёные; мутанты «опора с деревьями вместо без», «2019 по году цели», «f_dev не в лучшей по dev форме» пойманы
EVIDENCE: «8 passed»; `test_known_answer` × 3 формы (exp, T2a, T2v); мутанты — `test_mutant_opora_with_trees`, `test_mutant_t19_by_target_year`, `test_mutant_f_dev_in_version_form` (контракт на мутанте даёт AssertionError / нарушение «f_dev не отличается»)

## G2 — ряды версии в `ryady_x032/` совпадают побайтно с `ryady_x026/` (24 файла, имена `XGB_BAZA_…`)
CHECK: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st43_ryady --write (затем --check): `identical_to_old`
EXPECT: код 0; 24 из 24 файлов — sha256 равны
EVIDENCE: «файлов 48; нарушений 0 / ok»; `identical_to_old()` — пустой список (24 файла parquet и csv: sha256 `XGB_BAZA_*` = `XGB_X026_*`); тест `test_version_files_equal_old_bytewise` (подмена версии ловится)

## G3 — опора без деревьев: 24 файла `OPORA_LOGHAR_*`, 39492 строки на горизонт в full, ключи и rv равны рядам K14
CHECK: `st43_ryady --check` (раздел самопроверки)
EXPECT: строк 39492 на h1, h5, h22; ключи 0/0; rv отн. ≤ 1e-12; `f_dev` только у h22
EVIDENCE: «строк 39492; ключи 0/0; rv отн. 0.0e+00; f_dev нет / нет / есть» (h1 / h5 / h22)

## G4 — М17 опоры без деревьев по файлам потерь = `itog_x026/VKLAD.csv` («опора», full и 2019) до 6 знаков
CHECK: `st43_ryady --check`
EXPECT: А: 0.376777 / 0.656525 / 0.776789; 2019: 0.279621 / 0.386649 / 0.444231; Б печатается; М17 версии = `VYBOR_K11.csv` (9 из 9); h22 в лучшей по dev форме = «опора*» 0.774428
EVIDENCE: А 0.376777 / 0.656525 / 0.776789; Б 0.376910 / 0.656993 / 0.778562; 2019 0.279621 / 0.386649 / 0.444231 — совпали с VKLAD; версия А/Б/2019 h1 0.377919/0.378051/0.269554, h5 0.670719/0.671226/0.379763, h22 0.801046/0.803130/0.430517 — совпали; K14 А и Б совпали с запиской HAR-J (6 знаков); «опора*» h22 совпала (проверка в `opora_check`)

## G5 — `--check` пересчитывает и сверяет побитно; подмена файла ловится
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st43_ryady.py; `st43_ryady --check`
EXPECT: зелёные; `--check` код 0
EVIDENCE: «36 passed» (st43 ×3 файла + st38); `--check` — «файлов 48; нарушений 0», код 0; `test_check_catches_opora_tampering`, `test_opora_check_flags_wrong_m17`

## G6 — запись в `PROSMOTRY.csv`: прежние строки побайтно прежние, дописанное — про 17 / 85 / 374; повторный запуск не дублирует; `POPYTKI.csv` не изменён
CHECK: python3 -m models_v2.gl3v.xgbtik.st43_prosmotr --write (дважды) и --check; sha256 POPYTKI
EXPECT: первый запуск дописывает 6, второй 0; `--check` код 0; POPYTKI прежний; префикс 1375383 байта с sha256 `d816c2d08b5bb74e…`
EVIDENCE: «дописано строк: 6», затем «дописано строк: 0»; `--check` — «ok: префикс прежний, записей 6, POPYTKI.csv прежний»; POPYTKI sha256 `7356b920ef31b5f2…`, 1877 строк (1876 попыток); `git diff --stat` PROSMOTRY: 6 insertions, 0 deletions

## G7 — сторожа реестра и сверки кругов 8–11 остались зелёными после записи
CHECK: st30_run --check --krug 8, 9, 10, 11; полный прогон тестов пакета
EXPECT: «сверка: 3 файла совпали» ×4; тесты зелёные
EVIDENCE: «сверка: 3 файла совпали» ×4; полный прогон — «1891 passed in 488.19s» (`scratchpad/pytest_L2.txt`); проба во временной копии: запись с `krug = 8` даёт «расхождение: OTCHET_KRUG_8.md» — поэтому номер записи 12

## G8 — записка и `RYADY_X032.md` собираются командой из чисел самопроверки
CHECK: st43_ryady --readme; затем --check
EXPECT: код 0; 48 строк sha256; опора названа «логарифмическая HAR по панели 17 бумаг»
EVIDENCE: «записано docs/plany/xgb/tik/zakrytie»; в `RYADY_X032.md` 48 строк sha256 из `SHA256SUMS.txt`; таблицы не шире 60 знаков (assert в `st43_readme.table`)

## G9 — тесты листа и пакета
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st43_*.py tests/test_gl3v_xgbtik_st38_*.py
EXPECT: зелёные
EVIDENCE: «36 passed»; полный прогон 1891 passed, красных нет
