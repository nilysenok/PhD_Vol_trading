# GATES — круг 7, лист Л2 (Т19п, Т19с, Т19сп; слои уровня h22), 05.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=1`. Числа на full и 2019 не печатаются и не пишутся.

## G1 — тесты листа зелёные (известный ответ, вложение w = 0 / κ = 0, тождество среднего ln F, PIT без будущего, будущее не влияет, ключ кэша)
CHECK: python3 -m pytest tests/test_gl3v_xgbtik_st16_layers.py tests/test_gl3v_xgbtik_st16_cell.py -q
EXPECT: все тесты passed, 0 failed
EVIDENCE: 22 passed in 2.44s (05.12 17:45, код возврата 0)

## G2 — мутации пойманы (d ≤ D вместо t⁺ ≤ D; якорь без центрирования; якорь со сдвигом +1 день; слой не по ряду формы)
CHECK: python3 -m pytest tests/test_gl3v_xgbtik_st16_layers.py tests/test_gl3v_xgbtik_st16_cell.py -v | grep mutant
EXPECT: все `test_mutant_*` PASSED (тест проходит, только когда мутант ломает инвариант); «слой не по ряду формы» — `test_layer_is_fit_on_own_form_series`
EVIDENCE: PASSED: test_mutant_pairs_by_date_not_by_target_is_caught, test_mutant_xs_without_centering_breaks_identity, test_mutant_anchor_shifted_forward_sees_future, test_mutant_anchor_shifted_plus_one_day_is_caught; test_layer_is_fit_on_own_form_series — в составе 22 passed

## G3 — перенесённые слои совпадают с кодом ветки gl3-v-lgbm (`lgbm_h22a/layers.py`, `anchors.py`) побитно на случайных данных
CHECK: python3 docs/plany/xgb/tik/krug_7/st16_sverka_vetka.py
EXPECT: «сверка: совпало» по S1, S2, S3, параметрам и якорям
EVIDENCE: «сверка: совпало» (три seed, по 9492 строки, доля строк с ненулевым параметром 0,74–0,78; код возврата 0)

## G4 — ячейки шести ступеней готовы: 17 бумаг × 9 якорей (2017–2025) × h22 = 153 на ступень
CHECK: python3 -m models_v2.gl3v.xgbtik.st16_cell ; число json в `data/regen/gl3v/XGBTIK/cells/<ступень>/`
EXPECT: 153 json у каждой из шести ступеней; повторный запуск пишет 0 ячеек
EVIDENCE: первый запуск 17:43 — «записано ячеек 918» (6,7 с); повтор 17:45 — «записано ячеек 0»; json: T19p 153, T19s 153, T19sp 153, T19p_0 153, T19s_0 153, T19sp_0 153

## G5 — вложение на реальных ячейках (якорь 2017, dev): параметр 0 → прогноз формы побитно; первая дата — параметры 0; пол ≥ входа
CHECK: python3 -m pytest tests/test_gl3v_xgbtik_st16_cell.py -q -k real
EXPECT: passed
EVIDENCE: 2 passed, 7 deselected (T12_18gp12 и T18gp_0)

## G6 — dev-оценка записана: ступени × одиннадцать форм, только dev (даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; 2019 не выдаётся)
CHECK: python3 -m models_v2.gl3v.xgbtik.st16_ocenka
EXPECT: `OCENKA_dev_L2.csv`: M17, M16_bez_IRAO, D1 по шести ступеням слоёв (+ строки источников T12_18gp12, T18gp_0), 11 форм
EVIDENCE: «окно dev: записано 264 строк» = 8 ступеней × 11 форм × 3 метрики; в столбце metrika только M17 / M16_bez_IRAO / D1 (по 88)

## G7 — границы владения: прежние файлы пакета и тесты не изменены
CHECK: git status --short models_v2/gl3v/xgbtik tests | grep -v '^??' ; git diff --stat HEAD -- models_v2 tests
EXPECT: пусто (st16_* и tests/test_gl3v_xgbtik_st16_* — только `??`)
EVIDENCE: вывод пуст по обеим командам (17:46); `??` — st16_{layers,stages,cell,ocenka}.py, два теста листа; st15_* — чужого листа Л1

## G8 — числа full / 2019 нигде не напечатаны и не записаны
CHECK: cut -d, -f4 docs/plany/xgb/tik/krug_7/OCENKA_dev_L2.csv | sort | uniq -c ; просмотр логов `data/regen/gl3v/XGBTIK/logs/st16_*.log`
EXPECT: метрики только M17 / M16_bez_IRAO / D1 (нет `god_*`, `M17_2019`); в логах — только счётчики и dev-значения M17
EVIDENCE: 88 D1, 88 M16_bez_IRAO, 88 M17, 1 заголовок; `st16_cell.log` — счётчик ячеек. Дата цели dev-строк ≤ 31.12.2021 обеспечена фильтром parquet при чтении (`st16_ocenka.read_dev`) и тестом `test_real_dev_anchor_2017_nesting` (max date ≤ 2017-12-31)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
