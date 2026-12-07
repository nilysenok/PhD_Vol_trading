# GATES — ИТ-Л1: сравнение версии с HAR-J K14, тест Дибольда — Мариано, вклад опоры и деревьев, 08.12.2026

Основа: `zadaniya/POSLE_CELEJ.md` (лист ИТ-Л1), `zadaniya/KRUG_8.md` («Общее»), `.claude/rules/polnota.md`. Команды — из корня копии, `OMP_NUM_THREADS=1`.
Код (новый): `models_v2/gl3v/xgbtik/st37_dm.py` (чистые расчёты: окна чтения А, ряд d_t, DM), `st37_data.py` (чтение рядов версии, опоры, K14), `st37_calc.py` (расчёт), `st37_tabl.py` (таблицы), `st37_run.py` (`--write` / `--check`).
Тесты: `tests/test_gl3v_xgbtik_st37_{dm,mutanty,tabl,helpers}.py`. Версию брать только из `krug_11/VYBOR_K11.csv`. Базовый отпечаток до работы: `POPYTKI.csv` sha256 `7356b920ef31b5f253ef6f9d66115c4530ebee61fd8acd60ed1d70400cde6d46`, 1877 строк (шапка + 1876 попыток).
Гейты записаны до первой правки кода; закрыты после (EVIDENCE — вывод команд 08.12.2026).

## G1 — известный ответ: ряд K14 против самого себя даёт разницу 0 (все окна), p не определён (вырожденный d_t); М17 K14 чтения А = 0,482459 / 0,729579 / 0,901400
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st37_dm.py -k "self or k14_m17"`
EXPECT: passed
EVIDENCE: код 0; `3 passed, 5 deselected` (синтетика: разница 0 и p = nan; реальные ряды: М17 K14 = README до 6 знаков на трёх h, тест 2019 отдельного прогона 0,298536 / 0,407206 / 0,462513; K14 против K14 на реальных рядах: разность 0, «лучше» 0 бумаг)

## G2 — ряд d_t: вес строки 1 / (17 · n бумаги), сумма по бумагам даты; сумма ряда = М17(версии) − М17(базы) на общих строках (синтетика с ручным ответом, у T00 на одну строку меньше)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st37_dm.py -k "weights or properties"`
EXPECT: passed
EVIDENCE: код 0; `2 passed, 6 deselected` (ручной d_t по двум датам; 18 свойств `props` — М17 четырёх окон, d_t циклами, сумма d_t, знак, цепочка шагов, чтение А, отказы)

## G3 — мутанты пойманы (копии модуля во временном каталоге): окно без 2022 по году цели; вес строки без деления на n бумаги; база — K11 вместо K14 (две формы); знак разности; чтение Б вместо А; 2019 по году цели; М17 по строкам; окно без 2022 не исключает 2022; dev без отсечки по цели; d_t — среднее вместо суммы
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st37_mutanty.py`
EXPECT: passed (немутированная копия — все свойства верны, каждый мутант роняет своё)
EVIDENCE: код 0; `13 passed` (9 мутантов `st37_dm` + немутированная копия + 2 мутанта «база K11» (с проверкой sha и с отключённой) + немутированный `st37_data`)

## G4 — SRAVNENIE_K14: версия из `VYBOR_K11.csv` по трём h; М17 версии в чтении А и Б и dev совпадают с `VYBOR_K11.csv` до 6 знаков; М17 K14 = README; окна full / без 2022 / 2019 (общий прогон) + справка по отдельному прогону HAR-J 2019; оба p
CHECK: `OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st37_run --check` (сверка с `VYBOR_K11.csv` и README встроена в `st37_calc.compute`, расхождение — отказ); `pytest tests/test_gl3v_xgbtik_st37_tabl.py -k known_numbers`
EXPECT: код 0; файлы совпали побитно
EVIDENCE: код 0; `8 из 8 файлов совпали побитно`; тест `test_version_and_known_numbers_in_sravnenie` зелёный (full А, full Б, 2019 версии = VYBOR_K11.csv; K14 = README)

## G5 — VKLAD: по каждому h цепочка K14 → опора `T28lxc62g_0` (форма версии и лучшая по dev) → версия; рядом `T28lxc62gb25` (лучшая по dev среди открытых форм), старая версия X-025 и `T28st_0`; шаги в % и тест на каждом шаге; все пары открыты в `POPYTKI.csv`
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st37_tabl.py -k "vklad or opened"`
EXPECT: passed
EVIDENCE: код 0; `4 passed, 10 deselected` (шаги складываются: (1 + опора/K14)(1 + версия/опора) − 1 = версия/K14 на трёх окнах и трёх h; 9 пар (ступень, форма) открыты на full и 2019; в `POPYTKI.csv` 1876 попыток)

## G6 — PO_GODAM (QLIKE по годам 2017–2025: версия, опора без деревьев, K14; три h) и TIKERY (17 бумаг: версия против K14, full А и 2019); среднее по 17 бумагам TIKERY = М17 из SRAVNENIE_K14, K14 пересчитан независимо из файлов потерь
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st37_tabl.py -k "godam or tikery"`
EXPECT: passed
EVIDENCE: код 0; `6 passed, 8 deselected`

## G7 — команды `st37_run --write` и `--check`: файлы записаны, повторный пересчёт побитно тот же; в шапке каждого файла — статус «тест 2019–2025, потолок: выбор среди 1876 открытых пар», версия по горизонтам, источники и sha256 входов
CHECK: `OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st37_run --write` затем `--check`; `grep -c "потолок: выбор среди 1876" itog_x026/{SRAVNENIE_K14,VKLAD,PO_GODAM,TIKERY}.md`
EXPECT: код 0 у обеих; в каждом из четырёх файлов 1
EVIDENCE: `--write` — записано 8 файлов; `--check` — `8 из 8 файлов совпали побитно` (повторен три раза, в том числе без `OMP_NUM_THREADS`); grep — 1 / 1 / 1 / 1; тест `test_rerun_is_bitwise_same` зелёный

## G8 — ширина блоков таблиц в .md не больше 60 знаков (шапка с путями и sha256 — вне блоков)
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st37_tabl.py -k "header or width"`
EXPECT: passed
EVIDENCE: код 0; `8 passed, 6 deselected` (ширина четырёх md и шапки md/csv)

## G9 — новых пар не открыто, `POPYTKI.csv` не изменён, данных после 27.02.2026 не читали, существующие файлы пакета не менялись
CHECK: `shasum -a 256 docs/plany/xgb/tik/POPYTKI.csv; wc -l docs/plany/xgb/tik/POPYTKI.csv; git status --short models_v2 tests docs/plany/xgb/tik | grep -v "^??" | wc -l`
EXPECT: sha256 как до работы (см. шапку); 1877 строк; 0 (в `git status` только новые файлы `??`)
EVIDENCE: `7356b920ef31b5f2…` (совпало с шапкой); `1877`; `0`. Данные после 27.02.2026 не читались: панель — срез 27.02.2026 (`st26_cel`, цели января 2026 до 29.01.2026), ряды K14 — файлы full и T2019 до 03.02.2026

## G10 — полный прогон тестов пакета: до работы 5 красных (`sravn_k7_version` ×3, `tabl_k7_real`, `tabl_real` — остаток X-025), после — те же
CHECK: `python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > docs/plany/xgb/tik/itog_x026/pytest_L1.txt`
EXPECT: красные — только перечисленные пять; st37 — все зелёные
EVIDENCE: до работы (01:27): `5 failed, 1706 passed in 440.64s`; после (01:38): `5 failed, 1781 passed in 490.66s` — те же пять: `sravn_k7_version::{test_real_versions_are_those_of_the_round, test_chapter_3_files_match_a_fresh_build, test_sravnenie_matches_otchet_krug_7}`, `tabl_k7_real::test_shrink_cells_equal_source_cells_independently`, `tabl_real::test_check_writes_nothing_and_files_are_in_tabl_dir`; вывод — `itog_x026/pytest_L1.txt`

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
