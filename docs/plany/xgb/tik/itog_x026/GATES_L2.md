# GATES — лист ИТ-Л2 (ряды прогнозов и дневные потери версии K11 для гибрида), 08.12.2026

Файл написан до первой правки кода (EVIDENCE заполнен по ходу, 08.12 01:3x–02:0x). Статус: разработка; данные после 27.02.2026 не читаются; `POPYTKI.csv` не меняется (sha256 до работы `7356b920ef31b5f2…`, 1876 попыток); новых пар не открываю — читаются только ячейки пар круга 11, уже открытых.
Версия — только из `krug_11/VYBOR_K11.csv` (h1 `T28lxc62gv100 · T2v`, h5 и h22 `T28lxc62gv25 · T2a`); опора без деревьев — `T28lxc62g_0` в той же форме.

## G1 — чистые функции рядов (потери, v_m17, god, tp_le_2025, repl, форма) на синтетике с известным ответом; мутанты пойманы
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st38_ryad.py
EXPECT: зелёные; мутанты «loss при rv ≤ 0 не пуст», «v_m17 по году цели», «форма не применена (f = exp ln-прогноза без поправки)» пойманы
EVIDENCE: «10 passed in 0.46s»; мутанты — `test_mutant_loss_not_empty_at_rv_le_0`, `test_mutant_v_m17_by_target_year`, `test_mutant_form_not_applied` (T2a и T2v): `contract()` на мутанте даёт AssertionError, на боевом коде проходит (`test_known_answer` × 3 формы)

## G2 — самопроверка и CLI: `--write` пишет 36 файлов (3 ряда full, 3 ряда T2019, 3+3 потерь, parquet и csv — 24 файла плюс SHA256SUMS), `--check` побитно
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st38_ryady.py
EXPECT: зелёные; тест CLI на синтетических ячейках во временном каталоге; мутант «csv не совпадает с parquet» / «подмена файла» ловится `--check`
EVIDENCE: «7 passed in 0.68s»; запись 24 файла (12 таблиц × parquet и csv; «36» в формулировке — описка, верно 24 + `SHA256SUMS.txt`), подмена csv ловится (sha256 и текст), подмена parquet с пересчитанным sha256 ловится побитной сверкой с пересчётом

## G3 — ряды записаны на боевых ячейках; sha256 рядом
CHECK: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st38_ryady --write
EXPECT: код 0; 24 файла и SHA256SUMS.txt в `data/regen/gl3v/XGBTIK/ryady_x026/`; строк на горизонт 39492 (full)
EVIDENCE: «файлов 24; нарушений 0 / ok»; `ls` — 25 записей (24 + SHA256SUMS.txt), 40 МБ; строк ячеек 39492 на h1, h5, h22; целей из панели 17 / 85 / 374

## G4 — М17 по файлам потерь = числам VYBOR_K11.csv (А, Б, 2019) до 6 знаков, три горизонта
CHECK: python3 -m models_v2.gl3v.xgbtik.st38_ryady --check
EXPECT: код 0; девять чисел совпали до 6 знаков
EVIDENCE: h1 0.377919/0.378051/0.269554; h5 0.670719/0.671226/0.379763; h22 0.801046/0.803130/0.430517 (А/Б/2019) — совпали с VYBOR, «нарушений 0», код 0

## G5 — ключи (ticker, date) совпадают с рядами K14 (39492 строки на горизонт), rv совпадает с rv K14 до 1e-12
CHECK: тот же `--check` (раздел «K14»)
EXPECT: расхождение множеств ключей = 0 по каждому h (иначе показано); макс. отн. расхождение rv ≤ 1e-12
EVIDENCE: «строк 39492 (K14 39492); ключи расходятся 0/0; rv отн. 0.00e+00» на h1, h5, h22

## G6 — ряд d_t против K14 по рецепту README HAR-J: сумма = М17(K14) − М17(версии) на общих строках
CHECK: тот же `--check` (раздел «d_t»)
EXPECT: |сумма d_t − (М17(K14) − М17(версии))| ≤ 1e-12 по каждому h
EVIDENCE: 2325 дат; сумма d_t / разность: h1 0.104540 / 0.104540; h5 0.058860 / 0.058860; h22 0.100354 / 0.100354 (допуск 1e-12 проверен кодом, `diff_ok`)

## G7 — `--check` после записи: пересчёт и побитная сверка файлов, sha256 из SHA256SUMS.txt
CHECK: python3 -m models_v2.gl3v.xgbtik.st38_ryady --check
EXPECT: код 0, «ok»
EVIDENCE: «файлов 24; нарушений 0 / ok» (повторён после `--readme`, файлы неизменны)

## G8 — RYADY.md: пути, схема, sha256 всех файлов, числа самопроверки, пример чтения, оговорки; числа в нём = вывод `--check`
CHECK: python3 -m models_v2.gl3v.xgbtik.st38_ryady --readme и сверка sha256 из RYADY.md с `shasum -a 256`
EXPECT: файл есть; sha256 в нём совпали
EVIDENCE: `--readme` записал `docs/plany/xgb/tik/itog_x026/RYADY.md`; цикл `shasum -a 256` по 24 файлам: ok=24 bad=0

## G9 — ограничения: POPYTKI.csv не изменён; существующие файлы пакета и тесты не изменены; полный прогон тестов пакета — красные только чужие
CHECK: shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv; git status --short models_v2 tests docs/plany/xgb/tik; полный pytest пакета (в файл)
EXPECT: sha `7356b920ef31b5f2…`; новые файлы только st38_*; красные — остаток X-025 и чужих листов, названы
EVIDENCE: sha `7356b920ef31b5f2…`, 1877 строк; изменённых отслеженных файлов нет (в `git status` мои — только `??` st38_*, тесты st38, `itog_x026/`); полный прогон: «5 failed, 1723 passed in 447.73s» — красные `sravn_k7_version` ×3, `tabl_k7_real`, `tabl_real` (остаток X-025), чужих красных нет

## ABANDON
нет

## Реестр
закрыто 9 из 9
