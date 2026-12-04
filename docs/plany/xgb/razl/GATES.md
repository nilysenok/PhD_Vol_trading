# GATES — лист Р (разложение пути XGBoost h5 и проект таблицы 2.8)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, ветка `gl3-v-xgb`, 04.12.2026. Запуск: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, из корня копии.
Продолжение 04.12.2026 (11:2x MSK): после появления рядов узлов 1–3 в `data/regen/gl3v/` разложение пересобрано, прежняя запись ABANDON G1b сохранена ниже без правок, закрытие записано отдельным блоком.

## G1. Воспроизведение записанных М17 узлов 5 и 7 до 4 знаков
CHECK: `python3 -W ignore -c "import pandas as pd; r=pd.read_csv('docs/plany/xgb/razl/RAZL_VOSPR.csv'); print(r[(r['ряд'].isin(['I5','XL6']))&(r['вариант']=='КЛ1')&(r['окно']=='full')][['ряд','записано','пересчитано','сошлось']].to_string())"`
EXPECT: I5 КЛ1 full 0,6230; XL6 КЛ1 full 0,6228 (до 4 знаков); все пересчитанные записанные числа — «да», «нет» — ни одного
EVIDENCE: I5 КЛ1 full записано 0,623009, пересчитано 0,623009; XL6 КЛ1 full записано 0,6228, пересчитано 0,622765 (0,6228). После подключения узлов 1–3 (04.12): сверено 26 записанных чисел, сошлось 26, не сошлось 0, ряда нет 0 (прежняя запись 04.12 утром: 24 числа, сошлось 14, ряда нет 10). Также сошлись K2 (0,749498 / 0,625841), печатный ряд (0,9187; D1 0,9555), XL6 К0 0,7430.

## G1b. ABANDON (запись утра 04.12, не правится): воспроизведение узлов 1, 2, 3 (0,8094 / 0,6321 / 0,6239 и пр.)
ABANDON: G1b — ряды `T2/T2-FULL.r2_h5_s{42,43,44}.parquet`, `U/T2U.Kv.r2_h5_s{42,43,44}.parquet`, `U/T2S2/D1_h5_s{42,43,44}.parquet` в `data/regen/gl3v/` отсутствуют в этой копии; ряды из других копий не брались; обучение запрещено заданием.
CHECK: `python3 -W ignore -c "from models_v2.gl3v.xgbfix import razl_data as D; print([D.available(k) for k in ('T2FULLR2','KVR2','D1')])"`
EXPECT: [True, True, True]
EVIDENCE: [False, False, False] — гейт не закрыт, ABANDON.

### G1b — закрыт 04.12.2026 после появления рядов (дирижёр досинхронизировал `data/regen`)
CHECK (тот же): `python3 -W ignore -c "from models_v2.gl3v.xgbfix import razl_data as D; print([D.available(k) for k in ('T2FULLR2','KVR2','D1')])"`
EXPECT: [True, True, True]; воспроизведение до 4 знаков: T2-FULL.r2 без КЛ full 0,8094; T2U.Kv.r2 КЛ1 full 0,6321; T2S2.D1 КЛ1 full 0,6239
EVIDENCE: `[True, True, True]`. `RAZL_VOSPR.csv`: T2-FULL.r2 без КЛ full записано 0,809427 / пересчитано 0,809427; T2U.Kv.r2 КЛ1 full 0,632096 / 0,632096; T2S2.D1 КЛ1 full 0,623947 / 0,623947 (точно, разность ≤ 2e-16). Калибровка T2-FULL.r2 — в манифесте КЛ4, не КЛ1: КЛ4 пересчитана отдельной графой, full 0,732651 (записано 0,732651), dev 0,413379 (записано 0,413379); КЛ1 у узла 1 в таблицах — справочная (одинаковая КЛ1 у всех узлов): full 0,6966, dev 0,4141. Строки с датой прогноза после 31.12.2025 при чтении не материализуются (тест `test_input_does_not_materialize_rows_after_2025`). Тест `test_g1b_recorded_numbers_of_nodes_1_3_reproduce_to_4_digits`.

## G2. Сумма вкладов = полный путь (1e-9)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_files.py::test_g1_g2_numbers_in_files tests/test_gl3v_xgbfix_razl_core.py::test_ladder_known_answer_and_identity`
EXPECT: passed; невязка тождества во всех 60 строках `RAZL_VKLAD.csv` ≤ 1e-9
EVIDENCE: `2 passed`; невязка 0,0 во всех окнах и обеих лестницах (dev, full, full строгое, 2022–2025; A: 7 шагов, B: 8 шагов — 4 × 15 = 60 строк; тест `test_all_eight_nodes_in_files_common_rows_equal_own_rows_and_no_merged_steps` — шаги 0→1→…→7 без объединённых). Полный путь full −0,295907 (0,9187 → 0,6228).

## G3. csv + md собраны из csv, `--check` совпадает с пересборкой и ничего не пишет
CHECK: `python3 -W ignore -m models_v2.gl3v.xgbfix.razl_run --check; python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --check; python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_files.py::test_check_writes_nothing_and_unknown_flag_refuses`
EXPECT: «файлы совпадают с пересборкой» ×2, rc 0; `1 passed`
EVIDENCE: 04.12 11:29 «РАЗЛОЖЕНИЕ: файлы совпадают с пересборкой» rc=0; «ТАБЛИЦА 2.8: файлы совпадают с пересборкой, у каждой ячейки есть источник» rc=0; sha всех файлов каталогов `razl/` и `tabl28/` до и после обоих `--check` равны (`shasum`); тест sha каталогов до и после — passed; `--help`/`--chek` → код 2 без записи.

## G4. Тесты и мутанты пойманы
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_core.py tests/test_gl3v_xgbfix_razl_files.py tests/test_gl3v_xgbfix_razl_nodes.py tests/test_gl3v_xgbfix_tabl28_note.py`
EXPECT: все passed
EVIDENCE: `29 passed` (19 прежних + 6 + 4 новых). Мутанты (копии модуля): среднее прогнозов вместо среднего потерь зёрен и первое зерно (№ 221 а); выброшенный шаг, знак Δ, вклад от неверной базы; перевёрнутые «лучше/хуже»; подмена числа и слова в md, подмена числа в csv; ячейка без источника; цель rv разных рядов; ряд не из 17 бумаг. Новые: КЛ4 узла 1 затирает графу «без КЛ» в лестнице (`test_kl4_row_does_not_leak_into_ladders_mutant_caught`, тождество цело — ловит только значение 0,8094); второе изменение у узла 3 (lr 0,04 → 0,05) видно в различиях по служебным файлам (`test_service_file_diffs_of_steps_and_two_changes_mutant`); подмена числа и признака в сноске таблицы 2.8 (`test_note_numbers_come_from_csv_and_substitution_caught`). Тест, закреплявший отсутствие рядов (`skipif` по узлам 4–6), заменён на `test_all_node_series_present_in_current_input`: отсутствие рядов — красный, не пропуск (№ 224 г).

## G5. У каждой ячейки таблицы 2.8 есть путь источника
CHECK: `python3 -W ignore -c "from models_v2.gl3v.xgbfix import tabl28_build as B; T=B.build(); print(len(T), B.missing_sources(T), len(B.sverka()), B.sverka_missing(B.sverka()))"`
EXPECT: `57 [] 24 []`
EVIDENCE: `57 [] 24 []` — у каждой строки таблицы и каждой строки сверки существующий путь источника; значений «не найдено» 3 (число деревьев исходных прогонов по h1, h5, h22: логов best_iteration нет).

## G6. (продолжение) Что меняется на каждом шаге — из карточек и служебных файлов
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_nodes.py::test_service_file_diffs_of_steps_and_two_changes_mutant tests/test_gl3v_xgbfix_razl_nodes.py::test_trees_of_nodes_match_independent_sources`
EXPECT: `2 passed`
EVIDENCE: `2 passed`; раздел 1а `RAZLOZHENIE_H5.md` (столбцы «по карточке» и «по служебным файлам рядов», у каждого шага путь источника); узел 2 — различается только `cols8 False → True`; узел 3 — единственное отличие HP — `max_depth 6 → 1`; узел 4 — HP без отличий, потолок ES 1000 → 200, убран `jump_annualized`; узел 5 — отбор верхних 5 по total_gain из 7; узел 6 — убраны `jump_lag1/5/22`. Деревья узлов 2 и 3 (106,1 и 410,9) совпали с `S2_FULL.md`; узла 1 — со служебным json.

## G7. (продолжение) Прежние числа узлов 0, 4–7 и тождество не изменились
CHECK: сверка копии прежних `RAZL_M17.csv` / `RAZL_VKLAD.csv` (до подключения узлов 1–3, сохранены в папке сессии) с новыми по ключам (узел, вариант, окно) и тест `test_all_eight_nodes_in_files_common_rows_equal_own_rows_and_no_merged_steps`
EXPECT: разность строк общих/своих и М17/D1 общие/свои = 0; вклады шагов 4→5, 5→6, 6→7 обеих лестниц равны прежним
EVIDENCE: 32 строки `RAZL_M17.csv` совпали по ключам, максимум разности по шести числовым столбцам 0,0 (строк общих и своих, М17, D1); все 24 шага 4→5, 5→6, 6→7 (A и B, четыре окна): М17 от, М17 к, вклад ΔQLIKE и изменение к предыдущему — разность 0,0 с прежними. Число общих строк прежнее: dev 21 386, full 39 488, full строгое 39 403, 2022–2025 18 017 (пересечение с новыми узлами ничего не отрезало: у каждого ряда те же ключи). Тест (из файлов): строк общих = строк своих и М17 общие = М17 свои у всех узлов.

## G8. (продолжение) Проект таблицы 2.8: итоговая h5 и сноска о сверке листа С
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_tabl28_note.py`
EXPECT: `4 passed`; итоговая h5 — `LAD.XG5.XL6.К1`; сноска «10 из 24» из csv
EVIDENCE: `4 passed`; во всех 19 строках h = 5 `итоговая версия` = `LAD.XG5.XL6.К1` (h1 `UPR8.XG1.I120`, h22 `UPR8.XG22.L6`); `TABL_2_8_SVERKA.csv` — 24 строки из `docs/plany/xgb/spec/S1_GIPERPARAMETRY.csv`, вне диапазонов docx 2.6 — 10 (h1: subsample; h5: max_depth, n_estimators, colsample_bytree, min_child_weight, reg_alpha; h22: max_depth, n_estimators, learning_rate, subsample), в пространстве поиска кода 24 из 24; независимый пересчёт из `params_h*.json` и `ISHODNYE.csv` дал те же 10. Сноска собрана генератором из csv.

## Правки по замечаниям независимой проверки (`docs/plany/xgb/proverki/VERIFY_RAZL.md`), 04.12.2026 (12:0x–12:1x MSK)

Запуск везде `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, из корня копии. Строки с датой прогноза после 31.12.2025 не материализуются; обучений нет.

## G9. Деревья, листья и модели — по уникальным (якорь, зерно) (замечание 1)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_trees.py`
EXPECT: `9 passed`; h5 XL6: 180,1 дерева, 360,2 листа по 27 моделям; h22 L6: 15 моделей; h1 I120 и узлы 4–5 без изменений; карточка H5 (`h5_summary.csv`: trees_mean 180,111, leaves_mean 360,222) совпадает
EVIDENCE: **красный до правки** (тот же тест до `unique_models`): `6 failed, 3 passed` — XL6 «181,6 по 30 моделям» ≠ 180,1 / 27, L6 «18 моделей» ≠ 15, синтетика с общим якорем 2021 — 4 модели вместо 3. После правки: `9 passed in 0.41s`. Число деревьев / листьев / моделей до → после: h1 `UPR8.XG1.I120` 120,0 / 1864 / 27 → без изменений; h5 `LAD.XG5.XL6` 181,6 (101–200) / 363 / 30 → 180,1 (101–200) / 360,2 / 27 (узлы 6 и 7); h22 `UPR8.XG22.L6` 51,0 / 306 / 18 → 51,0 / 306 / 15. Узлы 4–5 (K2, I5): 27 моделей, 183,6 / 182,7 — как были; узлы 1–3 — по столбцу `trees` рядов (27 уникальных пар), совпали с `S2_FULL.md` и json. Каждый из K2, I5, XL6 сверен со столбцом `trees` рядов parquet (dev + add) — равенство среднего, min и max. Сверка с карточкой H5: `h5_summary.csv` trees_mean 180,1111, leaves_mean 360,2222, min 101, max 200 — совпало (расхождений нет). Мутант (копия `razl_data.py` без дедупликации) ловится `test_dedup_mutant_is_caught`; повтор (якорь, зерно) с иным числом деревьев — отказ `ValueError`.

## G10. Шаг 0 → 1: формулировки и справочная строка «узел 1, одно зерно 42» (замечание 4)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_md.py::test_one_seed_row_step_0_to_1_in_csv_and_md tests/test_gl3v_xgbfix_razl_md.py::test_cited_lines_exist_in_code`
EXPECT: `2 passed`; шаг на зерне 42 −0,1170 против −0,1092 на трёх зёрнах (full); пункт про NaN со ссылками на код
EVIDENCE: `2 passed`. `RAZL_SPRAV.csv` (full, общие 39 488 строк): три зерна (среднее потерь) −0,109245; зерно 42 −0,117048; зерно 43 −0,100657; зерно 44 −0,110031 — шаг на одном зерне не меньше, чем на трёх, поэтому «1 → 3 зерна» не источник вклада (потери усредняются, ансамбля прогнозов нет). Пункт (а) уточнён: у печатного ряда пропуски заполнены медианой обучающей части (`moex_volatility/results/final/code/00_prepare_data.py:69–78`), остаток NaN и inf → 0 (`walk_forward_full.py:51–52`); у узла 1 NaN остаются NaN (`docs/otchety/gl3v/T2/C1_CARD.md:93`; воспроизведение X0 с медианой — `C1_CARD.md:92`). Тест проверяет, что процитированные строки содержат нужные фрагменты.

## G11. Описание КЛ1 по коду и пометка «контрфактически» у узла 0 (замечание 5)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_md.py::test_node0_kl1_counterfactual_mark_and_kl_order_phrase_from_csv tests/test_gl3v_xgbfix_razl_md.py::test_cited_lines_exist_in_code`
EXPECT: `2 passed`; под обеими лестницами фраза «вклад калибровки зависит от порядка (40,6 % … 55,2 %)», числа из csv; у узла 0 в графах «КЛ1» — †
EVIDENCE: `2 passed`. Процедура КЛ1 (раздел 2 `RAZLOZHENIE_H5.md`): c = exp(s²/2), s² — выборочная дисперсия (ddof = 1) ln(rv/F) по всем закрытым парам t⁺ ≤ d всех 17 бумаг кадра зерна, окно расширяющееся, пересчёт ежедневный, при числе пар < 60 c = 1; пути: `models_v2/gl3v/kal/pit.py:26–36, 53–61, 11, 95`, `kal/calc.py:48–49`, `t2s4/sel.py:40–42`; тест сверяет каждую процитированную строку с фрагментом кода. Фраза про порядок собрана из `RAZL_VKLAD.csv` (40,6 % и 55,2 %), стоит под лестницами A и B (2 вхождения). `RAZL_M17.csv`: новый столбец «примечание» — «контрфактически: в диссертации не применялась» у 4 строк узла 0 с КЛ1 (четыре окна), у остальных пусто.

## G12. Разброс зёрен вместо константы 0,00005 (замечание 3)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_ladder.py tests/test_gl3v_xgbfix_razl_md.py::test_noise_flags_recomputed_from_zerna_csv_and_words_in_md tests/test_gl3v_xgbfix_razl_md.py::test_zerna_files_check_writes_nothing_and_known_node1_seed_range`
EXPECT: passed; порог шага = полуразмах М17 между зёрнами 42–44 большего из двух узлов; граница строгая; числа вкладов те же
EVIDENCE: `6 passed` (ladder) + `2 passed` (md). `RAZL_ZERNA.csv` (8 узлов × без КЛ / КЛ1 × 4 окна; узел 0 — одно зерно, разброс не оценён). Порог пересчитан из `RAZL_ZERNA.csv` независимо от генератора по всем 60 строкам `RAZL_VKLAD.csv`. Шаги «в пределах разброса зёрен» (вклад ≠ 0): **full: A 3 → 4 (+0,0003 при пороге 0,00186); B 5 → 6 (−0,0002 при 0,00067)**; full строгое — те же два; dev: A 2 → 3, A 4 → 5, B 4 → 5, B 5 → 6; 2022–2025: A 3 → 4, A 5 → 6, B 3 → 4, B 5 → 6. Остальные шаги full (в том числе A 4 → 5 −0,0045, A 5 → 6 −0,0020, B 3 → 4 +0,0019, B 4 → 5 −0,0028) вне порога и подписаны «лучше» / «хуже». Шаг B 6 → 7 — ровно 0 — «без изменения». Мутанты (копии модулей): порог по меньшему узлу и нестрогое сравнение `<=` — пойманы `test_threshold_mutants_caught` (фрагмент мутации ищется, нет фрагмента — тест падает).

## G13. Лестница B: КЛ узла не берётся у соседнего узла (замечание 2)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_ladder.py::test_ladders_a_and_b_known_answer tests/test_gl3v_xgbfix_razl_ladder.py::test_mutant_kl_of_neighbour_node_in_ladder_b_is_caught`
EXPECT: `2 passed`; мутант `cols_b[i]` ← `cols_b[i − 1]` ловится без файлов на диске
EVIDENCE: `2 passed`. Синтетика: ряд узла — постоянный F = m·rv, QLIKE = q(1/m), М17 известен аналитически; у 7 рядов разные m без КЛ и с КЛ, три зерна с m(1 ± 0,02); вклады лестниц A и B во всех четырёх окнах = разностям аналитических М17 (до 1e-12). Мутант в копии `razl_build.py` (КЛ узла i взята у узла i − 1): тождество «сумма вкладов = путь» цело (невязка < 1e-12), но шаг 0 → 1 в лестнице B обнулился и значения ≠ ожидаемым — тест падает на мутанте; без фрагмента мутации тест падает (`assert count == 1`).

## G14. Проект таблицы 2.8 после правок и графа «источник значения исходной спецификации» (замечание 6)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_tabl28_src.py tests/test_gl3v_xgbfix_tabl28_note.py tests/test_gl3v_xgbfix_razl_md.py::test_m17_nodes_unchanged_against_recorded_values_and_trees_unique` и `python3 -W ignore -c "from models_v2.gl3v.xgbfix import tabl28_build as B; T=B.build(); print(len(T), B.missing_sources(T), len(B.sverka()), B.sverka_missing(B.sverka()))"`
EXPECT: passed; `57 [] 24 []`; число деревьев h5 — 180,1 по 27, h22 — 15 моделей
EVIDENCE: `4 passed` (src) + `4 passed` (note) + `1 passed`; `57 [] 24 []`. `TABL_2_8_PROEKT.csv`: новый столбец «источник значения исходной спецификации» — у 36 ячеек из `params_h{1,5,22}.json`: `moex_volatility/results/final/code/walk_forward_full.py#строка 110` (цикл по h = 1, 5, 22 открывает `models/xgboost/params_h{h}.json`; копия `moex_volatility/scripts/walk_forward_full.py` — та же строка 110), у остальных «—». `best_params.json`: поиск (`spec_orig.best_params_refs`, независимо — собственный обход в тесте и `grep`) нашёл 2 упоминания — обе записи в `03_train_boosting.py:186` и `:236`; чтений ни в `moex_volatility`, ни в `models_v2` (кроме проверочного кода листа С), ни в `scripts`: файл не используется ни одним скриптом; значения совпадают с `params_h*.json` в 1 ячейке из 24 (`TABL_2_8_SVERKA.csv`). Построчная сверка csv до/после: у `TABL_2_8_PROEKT.csv` изменились только 2 ячейки (деревья h5: «181,6 … по 30 моделям» → «180,1 … по 27 моделям»; h22: «по 18» → «по 15 моделям»), остальное совпало; новые столбцы и файл `TABL_2_8_BEST.csv` — добавление.

## G15. `--check` обоих скриптов rc 0 и ничего не пишет; тесты листа зелёные списком файлов; М17 и вклады не изменились
CHECK: `python3 -W ignore -m models_v2.gl3v.xgbfix.razl_run --check; python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --check`, sha каталогов `razl/` и `tabl28/` до и после; `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_core.py tests/test_gl3v_xgbfix_razl_files.py tests/test_gl3v_xgbfix_razl_nodes.py tests/test_gl3v_xgbfix_razl_trees.py tests/test_gl3v_xgbfix_razl_ladder.py tests/test_gl3v_xgbfix_razl_md.py tests/test_gl3v_xgbfix_tabl28_note.py tests/test_gl3v_xgbfix_tabl28_src.py`
EXPECT: «файлы совпадают с пересборкой» ×2, rc 0, sha равны; `54 passed`; построчная сверка прежних csv: М17, вклады, воспроизведение, цель, записанные — 0 расхождений
EVIDENCE: 12:07 `РАЗЛОЖЕНИЕ: файлы совпадают с пересборкой` rc=0; `ТАБЛИЦА 2.8: файлы совпадают с пересборкой, у каждой ячейки есть источник` rc=0; sha 16 файлов `razl/` и `tabl28/` до и после равны; `54 passed in 26.03s`. Построчная сверка прежних (копия до правок) и новых csv: `RAZL_M17.csv` 60 строк × 10 общих столбцов — 0 расхождений, max |Δ| 0,0; `RAZL_VKLAD.csv` 60 × 15 — 0, 0,0 (добавлены 4 столбца разброса); `RAZL_VOSPR.csv` 26, `RAZL_ZAPIS.csv` 16, `RAZL_CEL.csv` 7 — 0, 0,0; `RAZL_UZLY.csv` — 4 текстовые ячейки (деревья узлов 6 и 7; текст шага 0 → 1 и входов узла 0). М17 узлов и вклады не изменились.

## Круг 2 (дополнение 04.12 (круг 2), 12:3x–12:5x MSK по `date`): гейты G16–G22
Счёт: в прежнем реестре заголовков было 16 (G1, G1b, G2–G15), а записано «15 из 15»: G1b считался продолжением G1. Здесь счёт приведён к заголовкам: до круга 2 — 16 из 16.

## G16. Шаг 0 → 1 по dev (цепочка X0b → X1a → X2a → X4a.r2): числа читаются из `C1_DEV.md` и json решений, не вписаны; шкала названа; «дробить нечем» заменено
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_shag1.py`; `grep -c "дробить нечем" docs/plany/xgb/razl/RAZLOZHENIE_H5.md`
EXPECT: 5 passed; 0; в csv `RAZL_SHAG1.csv` D1 dev X0b 0,4929, X1a 0,4993, X2a 0,4980, X4a.r2 0,4364 (по C1_DEV.md строки 22, 23, 25, 66), «по одному» X2a-A 0,4933, X4a-A 0,4359 (строка 72)
EVIDENCE: `5 passed in 0.76s`; grep → 0. D1 dev (json, 6 знаков → md 4): 0,4929 → 0,4993 (+0,0063, +1,3 %, хуже) → 0,4980 (−0,0013, −0,3 %) → 0,4364 (−0,0616, −12,4 %); по одному к X0b: X2a-A +0,0004 (+0,1 %), X4a-A −0,0571 (−11,6 %). Шкала: D1_dev — среднее пяти годовых QLIKE 2017–2021, шкала О, пул по бумагам внутри года, три зерна; не М17 на общих строках и не окно full (раздел 3б). Расхождение числа md и json больше округления → `LookupError` (тест мутанта).

## G17. Заглядывание вперёд: «гипотеза H-1» → факт 135 из 211 с источником; нейтральная строка в выводах
CHECK: тот же файл (`test_leak_fact_from_report_and_in_nodes_csv_and_md`, `test_neutral_line_in_conclusions_about_step_0_to_1`); `grep -c "H-1" docs/plany/xgb/razl/*.csv docs/plany/xgb/razl/RAZLOZHENIE_H5.md`
EXPECT: passed; 0; `RAZL_ZAGLYAD.csv`: 135, 211, источник `docs/otchety/2026-10-25_vneshnie_dannye.md:1` и таблица вердиктов `:39–48`
EVIDENCE: passed; grep → 0 во всех файлах. Узел 1: «заглядывание вперёд исходной матрицы (135 из 211 внешних признаков, …:1, 39–48) устранено (X1a)»; в разделе 3б: «шаг 0 → 1 включает и устранение заглядывания вперёд (на dev ступень X1a: +1,3 % к X0b, хуже), и три остальных изменения»; чистое влияние отдельно от обработки пропусков — «не измерено».

## G18. Числа в тексте генераторов — только из данных или реестра `razl_const` (источник у каждого токена)
CHECK: `python3 -W ignore -m models_v2.gl3v.xgbfix.razl_scan; python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_literals.py`
EXPECT: сканер ничего не печатает; 6 passed (чистота 14 модулей, токены есть в своих файлах, мутанты «0,7327», «135 из 211», «36,9 %» ловятся)
EVIDENCE: сканер — пусто (14 модулей `razl_*.py`, `tabl28_*.py`); `6 passed`. Исправлены вписанные числа: `razl_doc.py:116` (КЛ4 0,7327 / 0,4134 → из csv узла 1), `razl_build.py:153` (0,9187 / 0,9555 → из `M17.md`, строка находится кодом), HP-H0 и потолок ES 1000 → из `t2/spec.py` и служебного json, 135 / 211, 234, число деревьев 106,1 / 410,9, листья → из отчётов. В реестре остаются: состав матрицы (23 + 99 + 80 + 32 = 234, `C1_CARD`), номер класса 221 и 17 бумаг (`mutations.md`), зёрна 42–44, patience 50, MIN_PAIRS 60, ссылки на строки, «85 пар» (= разность общих строк full и full строгого; тест).

## G19. Шапки md: sha256 входов; `--check` называет изменившийся вход
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_sha.py`; `wc -l docs/plany/xgb/razl/VHODY_SHA.csv docs/plany/xgb/tabl28/VHODY_SHA.csv`
EXPECT: 5 passed; csv входов в обоих каталогах; в тесте подмена sha → сообщение «изменился вход «имя» (путь)»
EVIDENCE: `5 passed`; `VHODY_SHA.csv` — `razl/` и `tabl28/` (группы: манифест, STUPENI, печатный ряд, params, ряды узлов, служебные json, документы-источники; у таблицы 2.8 — три манифеста, params_h1/5/22, ISHODNYE.csv, сверка листа С, карточки); sha равен независимому `hashlib` (выборка 5 файлов); новый и убранный вход называются отдельно; в md обоих файлов — таблица групп с sha256.

## G20. `razl_run --write` отказывает без записи, если записанное число узла не воспроизвелось
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_razl_refuse.py`
EXPECT: 4 passed; на копии манифеста во временном каталоге (число `m17_full` T2U.Kv.r2 + 0,01) `SystemExit` «ОТКАЗ без записи», каталог не создан; мутант без отказа — запись проходит (тест не пустой); честный вход пишет все 12 файлов и проходит `--check`
EVIDENCE: `4 passed in 21–29 s` (с подменой `D.FIX5` на временный манифест; боевой не менялся); сообщение называет ряд, записанное и пересчитанное числа.

## G21. Проект таблицы 2.8, круг 2: «как получено», ES-потолок, состав модели, точные версии; md без путей в теле
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_tabl28_how.py tests/test_gl3v_xgbfix_tabl28_note.py tests/test_gl3v_xgbfix_tabl28_src.py`; `cat docs/plany/xgb/tabl28/TABL_2_8_POTOLOK.csv`
EXPECT: passed; число моделей с деревьями = потолку: h1 27 из 27 (фиксировано 120), h5 12 из 27 (потолок 200), h22 15 из 15 (потолок 51); независимый пересчёт совпал; точные версии `T2S5.S1`, `T2S2.D1`, `T2S4.Kc` — из манифестов
EVIDENCE: `14 passed`; независимый пересчёт (свой обход json, модели по (якорь, зерно) без повторов) → (27, 27), (12, 27), (15, 15). Графа «как получено» (csv, у каждой из 57 ячеек): h1 — скорость обучения, subsample, … «унаследовано из params_h*.json», глубина 4 и 120 деревьев «выбрано на dev»; h5 — HP-H0 «задано карточкой версии (без подбора)», глубина 1 и потолок 200 «выбрано на dev»; h22 — «унаследовано» (в том числе потолок 51 равен исходному), глубина 3 и lossguide с 6 листьями «выбрано на dev»; путь карточки — в csv. Тело md не содержит `moex_volatility/`, `data/regen`, `.py` (пути — в сносках и csv). Блок «состав модели»: входы, зёрна, переоценка, калибровка; усреднение зёрен — потери; итоговый прогноз для пользователя — «не определено».

## G22. После круга 2: `--check` обоих скриптов rc 0 и ничего не пишет; тесты списком зелёные; М17 узлов и вклады шагов не изменились
CHECK: `python3 -W ignore -m models_v2.gl3v.xgbfix.razl_run --check; python3 -W ignore -m models_v2.gl3v.xgbfix.tabl28_run --check`, sha `razl/` и `tabl28/` до и после; `python3 -m pytest -q -p no:cacheprovider` по 13 файлам тестов листа (список в `OTCHET.md`); `cmp` прежних csv и новых
EXPECT: «файлы совпадают с пересборкой» ×2; sha равны; `80 passed`; `RAZL_M17.csv`, `RAZL_VKLAD.csv`, `RAZL_VOSPR.csv`, `RAZL_CEL.csv`, `RAZL_ZAPIS.csv`, `RAZL_ZERNA.csv`, `RAZL_SPRAV.csv` побайтно равны прежним
EVIDENCE: rc 0 ×2; sha 22 файлов `razl/` и `tabl28/` до и после `--check` равны; `80 passed in 55.94s` (из них 26 новых); `cmp` — 7 csv побайтно равны копии до круга 2 (М17 узлов и вклады шагов не изменились); изменились `RAZL_UZLY.csv` (текст узла 1 и узла 0: H-1 → факт) и `TABL_2_8_PROEKT.csv` (+2 столбца «как получено»); новые файлы: `RAZL_SHAG1.csv`, `RAZL_ZAGLYAD.csv`, `VHODY_SHA.csv` ×2, `TABL_2_8_POTOLOK.csv`, `TABL_2_8_TOCHNYE.csv`.

Реестр: закрыто 22 из 22 (G1, G1b — закрыт 04.12 после появления рядов, причина ABANDON устранена, запись утра сохранена и не удалена; G2–G8; G9–G15 — правки по проверке; G16–G22 — круг 2). Прежний счёт «15 из 15» при 16 заголовках приведён к 16 из 16 до круга 2. Pending: 0. ABANDON, не снятых: 0.
