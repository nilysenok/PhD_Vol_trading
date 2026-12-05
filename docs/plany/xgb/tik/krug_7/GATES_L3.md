# GATES — лист Л3 круга 7 (Т20г, Т20м, Т20мс), исполнитель Л3, 05.12.2026

Все CHECK — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=1`. Числа full и 2019 нигде не печатаются.

## G1 — тесты листа зелёные (известный ответ на синтетике, мутации, ключ кэша, сдвиг входа)
CHECK: python3 -m pytest tests/test_gl3v_xgbtik_st17_*.py -q
EXPECT: все тесты passed, 0 failed
EVIDENCE: 19 passed in 2.65s (18:20, код 0); прежние st14 + store: 93 passed

## G2 — gamma = 0 в ячейке листа совпадает с готовыми кривыми T18gp12_5 (на выборке ячеек, пересчёт с нуля)
CHECK: python3 -m models_v2.gl3v.xgbtik.st17_sverka
EXPECT: «РАСХОЖДЕНИЙ 0» по всем проверенным ячейкам (h5 и h22, якоря 2017, 2020, 2023)
EVIDENCE: «ПРОВЕРЕНО ЯЧЕЕК 24; РАСХОЖДЕНИЙ 0» (SBER, LKOH, AFLT, VTBR; допуск 1e-9). Тикеры по умолчанию заменены с GAZP/IRAO на SBER/LKOH/AFLT/VTBR: GAZP и ROSN не входят в 17 бумаг (первая версия сверки упала на них, не на данных)

## G3 — ячейки T20g_5 готовы: 17 бумаг × h5, h22 × якоря 2017–2025 = 306
CHECK: python3 -m models_v2.gl3v.xgbtik.st17_run --proverka T20g_5
EXPECT: готово 306 из 306
EVIDENCE: «T20g_5: готово 306 из 306»

## G4 — ячейки T12_20g готовы (306), с остатками валидации
CHECK: python3 -m models_v2.gl3v.xgbtik.st17_run --proverka T12_20g
EXPECT: готово 306 из 306
EVIDENCE: «T12_20g: готово 306 из 306» (готовность включает остатки)

## G5 — ячейки T20m_5 и T12_20m готовы (h22: 17 × 9 = 153 каждая)
CHECK: python3 -m models_v2.gl3v.xgbtik.st17_run --proverka T20m_5,T12_20m
EXPECT: готово 153 из 153 у обеих
EVIDENCE: «T20m_5: готово 153 из 153», «T12_20m: готово 153 из 153»

## G6 — ячейки T12_20ms готовы (153), ряд = полусумма ŷ T12_18gp12 и T12_20m
CHECK: python3 -m models_v2.gl3v.xgbtik.st17_run --proverka T12_20ms
EXPECT: готово 153 из 153
EVIDENCE: «T12_20ms: готово 153 из 153»; полусумма — тест test_ms_cell_is_half_sum_and_equals_geometric_mean_of_linear_forms (в G1)

## G7 — dev-оценка записана: OCENKA_dev_L3.csv, одиннадцать форм, h5 и h22
CHECK: python3 -m models_v2.gl3v.xgbtik.st17_ocenka
EXPECT: файл docs/plany/xgb/tik/krug_7/OCENKA_dev_L3.csv; строк: T20g (T12_20g, T20g_5) × 2 h × 11 форм + T20m, T12_20m, T12_20ms × h22 × 11
EVIDENCE: «окно dev: записано 77 строк» = 4·11 + 3·11; пары: T12_20g, T20g_5 (h5, h22), T20m_5, T12_20m, T12_20ms (h22)

## G8 — реестр st17_stages: имена, цепочки, ключ меняется при смене gamma / n / списка монотонных / источника
CHECK: python3 -m pytest tests/test_gl3v_xgbtik_st17_stages.py -q
EXPECT: passed
EVIDENCE: 5 passed (входит в 19 passed G1)

## G9 — существующие файлы пакета и тесты не изменены
CHECK: git status --porcelain models_v2 tests | grep -v '??'
EXPECT: пусто (только новые файлы st17_* и test_*st17_*)
EVIDENCE: пусто (0 строк); новые: st17_{cell,ocenka,run,stages,sverka,vybor}.py и три test_*st17_*.py

## G10 — выбор (точка, gamma, n) по якорям записан в журнал листа
CHECK: grep -c "якорь" docs/plany/xgb/tik/krug_7/ZHURNAL_L3.md
EXPECT: ≥ 9 строк выбора по h5 и h22
EVIDENCE: 10 (якоря 2017–2021 по h5 и h22; якоря ≥ 2022 в журнал не выписаны — см. отступление 4 журнала)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
