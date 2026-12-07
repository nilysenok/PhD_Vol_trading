# GATES — лист К11-Л3: правило выбора круга 11, отчёт, файл кандидатов, умолчания (st30_*, st36_*); агент kodir, 07.12.2026

Основа: `zadaniya/KRUG_11.md` (лист К11-Л3), `zadaniya/KRUG_8.md` («Общее»), `krug_11/KARTOCHKA_K11.md` (п. 3–5), `.claude/rules/polnota.md`.
Запуск: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb && OMP_NUM_THREADS=1 python3 …`. Данные позже 27.02.2026 не читаются; по новым ступеням — только dev. Круг 11 НЕ открывается.
Исходное состояние: `POPYTKI.csv` sha256 `c403fe83a7a7ecf1…dd781c` (1173 строки, 1172 попытки); `PROSMOTRY.csv` `a5fca44a172f39f1…2576db` (7033 строки); `OTCHET_KRUG_10.md` `5440ccd44f47e1ce…fabb32`.
Известная ошибка круга 10, раздел (г): строки «опора … без дер.» берутся в форме выбора (T2v) для всех опор, а не в лучшей по dev форме своей ступени.

## G1 — правило круга 11 (`st36_pravilo`, чистая функция): одна опора из шести на три горизонта; h5 / h22 — только общие деревья (доля и форма свои на горизонт); h1 — общие или своей бумаги, ничья 0,1 % — общие; опора с допущенной парой на трёх горизонтах и наименьшим средним dev/K14; иначе — по числу взятых целей из восьми
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st36_pravilo.py
EXPECT: passed (известные ответы на синтетике: общий, полный, запасной случай)
EVIDENCE: 11 passed in 0.18s (мир: lpc62k выбрана на всех h; отношения 0,9669 / 0,9402 / 1,0189; запасной случай 7 / 4 / 2 цели из восьми)

## G2 — мутанты правила (каждый пойман): «h5 и h22 на разных опорах»; «h5 взяты деревья своей бумаги»; «выбор попал на st или lpceg»; «при отсутствии полной опоры берётся первая по алфавиту»; «допуск по чтению Б»; «дополнительная цель не проверяется»
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st36_mutanty.py
EXPECT: passed
EVIDENCE: 7 passed in 0.17s (6 мутантов + базовый ответ; первый вариант мутанта «st / lpceg» не ловился — ряд опор шёл по константе `SIX`, а не по строкам; исправлено в `st36_pravilo.by_opora` до сдачи, мутант пойман)

## G3 — раздел «рядом»: опора без деревьев — в лучшей по dev форме своей ступени (круги ≥ 10); круги 8 и 9 не меняются; тест красен на прежнем коде (форма выбора для всех)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st30_ryadom.py
EXPECT: passed; до правки кода — failed
EVIDENCE: до правки «4 failed» (вывод хука: нет `best_dev_rows` / `near_mode`); после «4 passed in 0.41s»; `--check --krug 8` и `--krug 9` после правки — «сверка: 3 файла совпали»

## G4 — отчёт круга 11: разделы (ж) «по шести опорам» и (г) «рядом» (опоры без деревьев восьми, `T28ob25` выбранной, пары на `st`, K14); все таблицы не шире 60 знаков; блок умолчаний (з)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st36_otchet.py
EXPECT: passed
EVIDENCE: 6 passed in 25.13s (синтетика: выбор T28lpc62kv50 на трёх h; попыток 130; `--check` совпал; запасной случай — «полной опоры нет — цель круга не взята»; `--suho` принимает файл и отказывает по неготовым без записи)

## G5 — файл кандидатов круга 11: `T28ov{u}`, `T28ob{u}` шести опор — выбор; те же на `st` и `T28o_0` восьми опор — рядом; `st` и `lpceg` в выбор не входят (Refusal до записи); `--kandidaty-k11[-check]`
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st36_kandidaty.py; python3 -m models_v2.gl3v.xgbtik.st30_run --kandidaty-k11-check
EXPECT: passed; «KANDIDATY.csv совпал; строк 192»
EVIDENCE: 7 passed in 1.05s; «KANDIDATY.csv совпал; строк 192»; все 64 ступени и горизонты сверены с `st35_stages.ST35`; 704 пары (ступень, форма) = 64 × 11 (пакет `default_st35`)

## G6 — отчёт круга 10 пересобран штатно (`--peresobrat --krug 10`), новых попыток нет, `POPYTKI.csv` не изменён побайтно, в `PROSMOTRY.csv` добавлены только строки просмотров; `--check --krug 10` совпал; кругов 8 и 9 `--check` совпал
CHECK: shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv; st30_run --peresobrat --krug 10; st30_run --check --krug 10 / 9 / 8
EXPECT: sha POPYTKI прежний; «попыток добавлено 0»; «сверка: 3 файла совпали» ×3
EVIDENCE: `POPYTKI.csv` `c403fe83a7a7ecf18fb4227be6280e265cda0f1b78dc0868e83f09e7f8dd781c` (прежний); «попыток добавлено 0, повторных просмотров 209»; `PROSMOTRY.csv` 7033 → 7242 строки; `--check` круги 8, 9, 10 — «сверка: 3 файла совпали» ×3 (после всех правок кода); лог — `peresborka_k10.log`

## G7 — `krug_11/UMOLCHANIYA.md` = умолчания круга 10 + У13; таблиц шире 60 знаков нет
CHECK: diff krug_10/UMOLCHANIYA.md krug_11/UMOLCHANIYA.md; pytest … st36_otchet.py -k umolch
EXPECT: различие — только добавленная У13 (строки 22–33); passed
EVIDENCE: diff — «21a22,33» (только добавление У13); таблиц в файле нет; тест широкой таблицы — passed (в составе 6 passed G4)

## G8 — регистрация пакета круга 11 (`st22_stages.EXTRA_PACKAGES`); стражи реестра зелёные
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st36_registraciya.py tests/test_gl3v_xgbtik_st33_registraciya.py tests/test_gl3v_xgbtik_sravn_reestr.py tests/test_gl3v_xgbtik_st14_reestr.py tests/test_gl3v_xgbtik_st22_reestr.py tests/test_gl3v_xgbtik_st32_kljuch.py
EXPECT: passed
EVIDENCE: см. полный прогон G10 (стражи и `st32_kljuch` зелёные); `st36_registraciya` 2 passed (мутант «пакет не подключён» пойман). Своя ошибка: первая версия регистрации роняла `st32_kljuch` в полном прогоне (ST32 пополнялся ступенями T28*) — исправлено возвратом ST32 в `register_all` и `restored()`

## G9 — `--suho --krug 11` и `--check` для круга 11: на синтетическом пакете форм принимает файл кандидатов; на боевых ячейках — «готово» или точный отказ «не готово: …» (ячейки листа К11-Л2 идут)
CHECK: python3 -m pytest … tests/test_gl3v_xgbtik_st36_otchet.py; python3 -m models_v2.gl3v.xgbtik.st30_run --suho --krug 11
EXPECT: passed; «сухая проверка: ошибок нет» или отказ по неготовым ячейкам
EVIDENCE: синтетика — passed (`suho` принимает: «ступеней 64, пар (ступень, форма) 128»); боевая — «сухая проверка: ОТКАЗ: не готово: T28lpc62kv25 h1: ячеек 0 из 153; …» (22:55: производные ступени шести опор; ступени `st` и `T28o_0` в перечне нет), «попытки и просмотры не записаны, full не читался»; `POPYTKI.csv` не менялся

## G10 — полный прогон тестов пакета: красные только известные (5 остатка X-025: `sravn_k7_version` ×3, `tabl_k7_real`, `tabl_real`) и вызванные незаконченной работой листов К11-Л1 / К11-Л2 (названы поимённо)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > krug_11/pytest_L3.txt
EXPECT: сводка «N failed, M passed»; каждый красный назван
EVIDENCE: «5 failed, 1706 passed in 796.57s» (`krug_11/pytest_L3.txt`); красные — ровно известные пять остатка X-025: `sravn_k7_version` ×3 (`test_real_versions_are_those_of_the_round`, `test_chapter_3_files_match_a_fresh_build`, `test_sravnenie_matches_otchet_krug_7`), `tabl_k7_real::test_shrink_cells_equal_source_cells_independently`, `tabl_real::test_check_writes_nothing_and_files_are_in_tabl_dir`; красных из-за К11-Л1 / К11-Л2 нет. Промежуточные прогоны: 6 и 7 красных — `st32_kljuch` и мои `st36_registraciya` (порядок тестов, утечки реестров) — исправлены, см. G8
