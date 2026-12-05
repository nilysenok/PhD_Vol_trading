# GATES — круг 7, лист Л5 (Т20ц: цель — средняя RV за горизонт), модули st19_*, 05.12.2026

Основа: `docs/plany/xgb/tik/zadaniya/KRUG_7.md` (разд. «Общее», «Лист Л5»), карточка `KARTOCHKA_STUPENEJ.md` (запись «блок X-021 … до счёта круга 7», Т20ц), `templates/GATES.md`. Только h5 и h22; числа full и 2019 не печатаются и не смотрятся; оценка — только dev (дата цели ≤ 31.12.2021). Гейты написаны до первой правки (19:15); EVIDENCE заполнено после счёта (19:55).

## G1 — цель обучения: среднее RV дней t+1…t+h своей бумаги; известный ответ на синтетике; пропуск в окне → строка без цели; будущее (даты после t+h) не входит
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st19_target.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 7 passed in 0.35s

## G2 — на реальной матрице (только даты ≤ 30.11.2021): y_h = RV дня t+h, цепочка y1 согласована с tp_h, средняя цель конечна и положительна
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st19_real.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 4 passed in 0.38s (первая версия теста упала на моём фильтре фикстуры — строки отбирались по дате цели, оставляя NaT в хвосте и дыру в рядах; исправлен фильтр теста на дату t, код цели не менялся)

## G3 — ячейки Т20ц: «-0» = опора на средней цели + средний остаток; tune/final воспроизводятся независимым пересчётом; цель метрики — RV одного дня t+h, не среднее; будущее не влияет
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st19_cell.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 9 passed in 1.46s (явные циклы numpy + МНК + xgboost: прогноз года, коэффициенты, средний остаток итоговой и настроечной моделей, s²-обуч ddof=1, rv ячейки = y_h, не среднее; число обучающих строк; исключение строк без средней цели; точка общего выбора)

## G4 — реестр ступеней и ключ кэша: смена любого параметра ступени (цель, поправка, опора, пол, границы, источник) — промах; реестр пакета после теста восстановлен
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st19_stages.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 5 passed in 0.81s (ключ меняется при смене TARGET.train, TARGET.bias, FLOOR_PCT, SN_FALLBACK, matrix, code, grid, total_gain, бумаги; нет источника — None). Первая версия теста сбрасывала общий K_SEL через monkeypatch.undo() и роняла st14_real при совместном прогоне — переписана на mock.patch.object; совместный прогон — G8

## G5 — мутации («попробуй сломать»): оценка по среднему, окно цели t+2…t+h и t+1…t+h−1, нет среднего остатка, остаток с неверным знаком, цель обучения — день, строка с t+h в прогнозном году в обучении, строки без цели не исключены, остаток по rv = 0 — каждая поймана
CHECK: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st19_mutanty.py -q`
EXPECT: passed, 0 failed
EVIDENCE: 10 passed in 1.79s (1 «исправленный код проходит все проверки» + 9 мутантов пойманы)

## G6 — справка T20c_0 посчитана (h5, h22, якоря 2017–2025, 17 бумаг = 306 ячеек) и её dev-оценка записана в файл до запуска кривых
CHECK: `python3 -m models_v2.gl3v.xgbtik.st19_ocenka --stupen T20c_0` и `ls data/regen/gl3v/XGBTIK/cells/T20c_0 | grep -c parquet`
EXPECT: `OCENKA_dev_L5.csv` содержит строки T20c_0 по h5 и h22 × 11 форм (22 строки); ячеек 306
EVIDENCE: «19:20:21 окно dev: записано 22 строк»; parquet 306 в cells/T20c_0, 306 в ostatki/T20c_0; «ОШИБКА» в логе st19_0.log — 0; оценка записана в 19:20, запуск кривых — 19:20:26

## G7 — кривые T20c_5 (306 ячеек) и итог T12_20c (306 ячеек) готовы, остатки 306/306, ошибок нет, dev-оценка записана
CHECK: `python3 -m models_v2.gl3v.xgbtik.st19_run --stupen T20c_5,T12_20c` затем `python3 -m models_v2.gl3v.xgbtik.st19_ocenka --stupen T20c_5,T12_20c`
EXPECT: «КОНЕЦ» без «ОШИБКА»; parquet 306 у каждой ступени; в файле 22 строки на ступень
EVIDENCE: лог st19_5.log: «КОНЕЦ T12_20c 2022-2025», «КОНЕЦ», строк «ОШИБКА» 0; parquet cells/остатки: T20c_5 306/306, T12_20c 306/306; `OCENKA_dev_L5.csv` — 66 строк данных (3 ступени × 2 h × 11 форм), dev-оценки записаны 19:52

## G8 — модули ≤ 500 строк, существующие файлы пакета и тесты не изменены, общий реестр не загрязнён при совместном прогоне, ступени регистрируются в том же виде, что st14_stages
CHECK: `git status --short | grep -E "st19|krug_7"`; `wc -l models_v2/gl3v/xgbtik/st19_*.py`; `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_xgbtik_st19_*.py tests/test_gl3v_xgbtik_st18_*.py tests/test_gl3v_xgbtik_st14_*.py -q`
EXPECT: правок вне владения от этого листа нет; каждый модуль ≤ 500; passed, 0 failed
EVIDENCE: модули 139 / 67 / 105 / 96 / 49 строк (456 всего); от Л5 изменений вне `st19_*`, `test_*st19_*`, `krug_7/` нет (другие `M` в `git status` — тесты/модули соседних листов); совместный прогон: 156 passed, 1 failed — `test_gl3v_xgbtik_st14_reestr.py::test_newest_wrapper_registry_knows_every_stage_of_battle_popytki` падает из-за чужого `st22_otchet.py` (лист Л8, нет `st22_register_all`; до моих тестов падает так же: st14_* отдельно — 81 passed, 1 failed). Моими тестами реестр не загрязняется (st19_* + st14_*: падение только это же)
