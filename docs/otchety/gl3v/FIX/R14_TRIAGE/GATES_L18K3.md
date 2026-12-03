# GATES Л18-К3 — таблица 2.8: цепочка выбора числа деревьев и подписи пути обучения F3, F2f, R2 (03.12.2026)

Копия `PhD_Vol_trading_gl3v`, ветка `gl3-v`, без коммита. Владение: `models_v2/gl3v/t2tab/{t_loss,collect,build}.py`, `TAB/CH2/*`, `COVERAGE/*`, `GL2/*`.

## Что установлено по T3c3.F3 (h = 22)
Число деревьев **не выбирается остановкой**. Цепочка:
1. `t3c3/fit.py:45-46` `noes_spec`: `ntrees = [int(core.load_params(H)["n_estimators"])]`; `core.load_params` (`t3/core.py:42`) читает `moex_volatility/models/lightgbm/params_h22.json` → `n_estimators = 1471` (`n_json`). Метаданные `data/regen/gl3v/T3/T3c3.NOES.full.h22.s42.json`: `spec.ntrees = [1471]`, `kind = "NOES"`, `steps[*].n_max = 1471`, `steps[*].n_es_unused` (размер неиспользованного блока ES, у шага 2017 — 3910).
2. `t3c3/fit.py:76-82` `fit_noes`: `eng._params(spec, H, seed, Y, n)` с `p["n_estimators"] = n` (`t3/eng.py:120-121`), `.fit(X[fit], y[fit])` — без `eval_set`, без `callbacks`; блок `es` из `make_split` только считается (`n_es_unused`). Утверждение `1 ≤ n_trees ≤ n_json` (строка 82): меньше n — только насыщение LightGBM (`min_split_gain = 0.0905` в params_h22.json), ключ `steps[*].n_trees` (среднее 633, мин 369, макс 1471 — строка n_estimators таблицы).
3. Из предыдущего этапа ранняя остановка не переносится: `C3_CARD.md` — `n_json` не мерился; ES-ступень цикла 2 (`T3c2.M1`) — только база сравнения (`F2base`), не источник n.
4. Метрика: `spec.metric = "qlike"` → `eng._params` ставит `metric = "None"` (`t3/eng.py:122-123`); пользовательской `eval_metric` у `fit_noes` нет (она есть только в `c2core.fit_one:69`). Patience (`core.PATIENCE = 50`, `t3/core.py:30`) на пути F3 не используется.
Прежний текст ячейки «QLIKE … на блоке ES (esy=1); patience 50» ошибочен: ни QLIKE, ни блока ES, ни patience на пути F3 нет.

## G1 — утверждения ячеек → строка кода / ключ метаданных → вердикт
| Версия | Утверждение ячейки | Подтверждение | Вердикт |
|---|---|---|---|
| F3 | L2 (regression), объектив по умолчанию | `params_h22.json` без `objective`; `eng._params` его не задаёт (`t3/eng.py:116-124`) | верно |
| F3 | цель ln(RV + 1e-10) | `c2core.matrix2` → `t3/c2core.py:49` `np.log(y + EPS)`, `EPS = 1e-10` (`t3/core.py:29`); вызов `t3c3/fit.py:run_series` с `tgt="ln"` | верно |
| F3 | «metric в параметрах не задан» | `eng.py:122-123` — для `spec.metric = qlike` задаётся `metric = "None"` | **исправлено** (metric='None', встроенная метрика отключена) |
| F3 | QLIKE как метрика отбора | `fit_noes`: нет `eval_metric` (`t3c3/fit.py:80`); `c2core.py:69` — не на этом пути | **исправлено** («не применяется») |
| F3 | блок ES (esy=1) | `fit_noes`: `eval_set` отсутствует; `steps[*].n_es_unused` | **исправлено** (в обучение и остановку не входит) |
| F3 | patience 50 | `callbacks` нет; `PATIENCE` в файле не используется | **исправлено** (не используется) |
| F3 | число деревьев | `t3c3/fit.py:46`, `params_h22.json: n_estimators 1471`, `spec.ntrees` | добавлено: n = n_json = 1471 |
| F2f | L2, objective и metric не заданы | `spec.metric = "l2"` (RG4f.full.h1.s42.json) → `_params` не ставит metric; `params_h1.json` без objective/metric | верно |
| F2f | ln(RV + 1e-10) | `t3c5/fit.py:126` `c2core.matrix2(h, feat, "ln", scope)` → `c2core.py:49` | верно |
| F2f | ES esy=1, patience 50, l2 по умолчанию | `c2core.py:65-73` (`eval_set`, `early_stopping(PATIENCE)`, `kw = {}` при `metric = l2`, строка 69); `make_split` P, esy 1 → блок Y−1 (`t3/eng.py:104-106`) | верно (подписи не менялись; `actual_source` дополнен файлами кода) |
| R2 | L2, ln(RV + 1e-10), objective/metric не заданы | `t3s2/fit.py:36-40` `eng._params`, `eng.py:72` (`np.log(y + EPS)`); spec ряда Us.L4: `metric = "l2"` | верно |
| R2 | блок ES esy=2 (Y−2…Y−1), patience 50 | `t3s2/fit.py:40`, `eng.make_split:101-106` | **уточнено**: при fit короче `MIN_FIT_DAYS = 378` дней блок — только Y−1 (`t3/eng.py:29, 103`); проверено расчётом `make_split` на `pit_med`: шаг 2017 — ES 2016, шаги 2019–2021 — Y−2…Y−1 |

## G2 — ячейки до / после дословно (`2_8_gbm.csv`, столбец `actual`; НЕ менялись числа HP, деревьев, периоды)
**T3c3.F3 · целевая функция**
До: `L2 (regression) по ln(RV + 1e-10); objective и metric в параметрах не заданы (умолчание LGBMRegressor) (t3c3/fit.py, fit_noes; t3/c2core.py, matrix2; moex_volatility/models/lightgbm/params_h22.json)`
После: `L2 (regression, объектив по умолчанию LGBMRegressor) по ln(RV + 1e-10); objective в параметрах не задан; metric='None' (встроенная метрика отключена: spec.metric = qlike, t3/eng.py: _params) (t3c3/fit.py, fit_noes; t3/c2core.py, matrix2; moex_volatility/models/lightgbm/params_h22.json)`

**T3c3.F3 · метрика отбора**
До: `QLIKE (пользовательская eval_metric eng.qlike_eval, t3c3/fit.py, fit_noes: fit без eval_set) на блоке ES (esy=1); patience 50; kind=NOES (в метаданных: ES-блок шага не используется для обучения — поле n_es_unused); нет источника: прямое описание NOES (искали: ряд .s42.json, t3/c2core.py)`
После: `не применяется: ранней остановки нет — t3c3/fit.py, fit_noes: fit без eval_set; блок ES в обучение и остановку не входит (в метаданных шагов n_es_unused); число деревьев не выбирается, а задано спецификацией: n = n_json = n_estimators из moex_volatility/models/lightgbm/params_h22.json (1471; t3c3/fit.py: noes_spec), меньше n — только если LightGBM прекращает рост сам (min_split_gain), patience 50 не используется`

**T3S2.R2 · метрика отбора**
До: `l2 (умолчание) на блоке ES (esy=2); patience 50 (t3s2/fit.py, fit_model)`
После: `l2 (умолчание) на блоке ES (esy=2: блок Y−2…Y−1; если fit короче 378 торговых дней — только Y−1, t3/eng.py: make_split); patience 50 (t3s2/fit.py, fit_model)`

**T3c5.F2f** — целевая функция и метрика: текст без изменений; изменён только `actual_source` (добавлены `params_h1.json`, `t3/core.py`, `t3/c2core.py`, у метрики — `t3/core.py`, `t3/c2core.py`, `t3/eng.py`).
`actual_source` F3: цель — метаданные + `params_h22.json`, `t3/core.py`, `t3/eng.py`, `t3/c2core.py`, `t3c3/fit.py`; метрика — метаданные + `params_h22.json`, `t3/eng.py`, `t3c3/fit.py`. R2 метрика — добавлен `t3s2/fit.py`.
`git diff` 2_8: 5 пар строк (F2f ×2 только источник, R2 ×1, F3 ×2); остальные строки и числа — побайтно прежние. Защита от ложной подписи: `t_loss._noes_fit_text` отказывает сборке, если в `fit_noes` появятся `eval_set`/`callbacks`/`early_stopping` или n перестанет браться из params_h{H}.json; `build.CODE_PINS` + `t3c3/fit.py`.

## Предшественник (L18-К2): G1/G2 подписей пути обучения (из `git show HEAD`)
Заменено «t3/core.py, fit_step» на фактические функции пути: R2 — «t3s2/fit.py, fit_model; t3/eng.py, matrix и _params» (целевая) и «t3s2/fit.py, fit_model» (метрика); F2f — «t3/c2core.py, fit_one; matrix2» / «t3/c2core.py, fit_one»; F3 — «t3c3/fit.py, fit_noes; t3/c2core.py, matrix2» (целевая) и «…fit_noes: fit без eval_set» (метрика, вместе со старым QLIKE/ES-текстом, исправленным здесь). Проверка функций по тексту — `t_loss.FIT_PATH` / `_fit_sig` (отказ, если функции нет). Вопрос предшественника (F3: «QLIKE на блоке ES») — закрыт выше.

## G3 — `--check` (rc)
t2tab.build 0 · cov.build 0 · tab3 0 · svod.build 0 · pres.build 0 · otd.build 0 · otd.otchet 0 · fig4.build 0 · GL2 `build.py --check` 0 («расходится 0») · `inputs_check.py` 0. Порядок: `t2tab.build --write` → `cov.build --write` → пин 2_8 в `GL2/scripts/lib.py` (`2cebff6c86d803af`) → GL2 `build.py`.

## G4 — `pytest -q -p no:cacheprovider tests/test_gl3v_r14i_tab28.py tests/test_gl3v_t2tab*.py tests/test_gl3v_cov*.py tests/test_gl3v_r14_ch2.py`
4 failed, 225 passed. Все красные — закрепление прежних подписей (тесты не менялись):
- `test_gl3v_r14i_tab28.py::test_qlike_numbers_and_other_tables_equal_commit_4930f746c` — сверка 2_8 с коммитом 4930f746c: изменились подписи R2/F3 и `actual_source` F2f/F3 (числа QLIKE те же);
- `test_gl3v_r14i_tab28.py::test_r2_value_reproduced_from_named_source_only[метрика отбора]` — оракул ждёт старую подпись «(esy=2); patience 50 (t3/core.py, fit_step)»;
- `test_gl3v_r14i_tab28.py::test_metric_row_ok_and_mutants_caught` — то же;
- **новый:** `test_gl3v_t2tab_r5_gbm.py::test_real_rows_cover_every_boosting_row_without_default_wording` — строка 35 требует, чтобы метрика F3 содержала «QLIKE» и «NOES»; новый (верный) текст говорит «не применяется», QLIKE на пути F3 нет.

## G5 — `git status`
Изменено: `models_v2/gl3v/t2tab/{t_loss,collect,build}.py`; `TAB/CH2/{2_8_gbm.csv,SNAPSHOT.json}`; `COVERAGE/{COV_SNAPSHOT.json,DISSERTATION_COVERAGE.md,STATUSY.md,TSELI_12.md}`; `GL2/{CH2_SOURCES.csv,scripts/lib.py}`; новый `FIX/R14_TRIAGE/GATES_L18K3.md`. Прочее — прежние неотслеживаемые `data/*`.
