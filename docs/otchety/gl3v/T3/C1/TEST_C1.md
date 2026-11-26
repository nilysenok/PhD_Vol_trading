# TEST_C1 — тестировщик команды №3 (LightGBM), цикл 1 (Ж-309, лист T3-T)

Статус: разработка, scope dev; код `models_v2/gl3v/t3/` не правился. Тесты: `tests/test_gl3v_t3_*.py` (10 файлов), `tests/gl3v_t3_helpers.py`.
Мутанты — копии модулей в scratchpad `.../scratchpad/gl3v/T3T/` (основное дерево не меняется). Реальные ряды `data/regen/gl3v/T3/`,
реестр `REESTR.csv` и отчёты только читаются (md5 реестра до = после); записи тестов — в tmp. Обучение — настоящий LightGBM 4.6.0, 1 поток,
маленькие синтетические данные (HP — `patch_params`), общий прогон ≈ 7 с.

## Гейты (GATES)

Общая команда: `OMP_NUM_THREADS=1 python3 -m pytest tests/test_gl3v_t3_*.py -q -W ignore -rxX` — EXPECT: `90 passed, 8 xfailed`, код 0.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | деление D/P, esy=2, ES-блок вне fit (№ 99; MT3-01…03), 6 мутантов | `pytest tests/test_gl3v_t3_split.py` | 9 passed | 9 passed |
| G2 | dart без ES = S0 (n деревьев = потолок, `best_iteration` 0, предупреждение), gbdt останавливается; `best_iteration` от ES-блока, не от теста; refit n = best_iteration и пары до 31.12.(Y−1); f_es без дообучения; QLIKE-метрика ES; PIT прогноза; S1a(eng) = core побитно; MT3-05 | `pytest tests/test_gl3v_t3_fit.py` | 13 passed | 13 passed |
| G3 | K1…K6 известными ответами, K1p (Y−1; Y₀ → 1), K3, K4, аналитика K5 и K1 = exp(σ²/2), PIT (будущие шаги), apply_k, контроль к1; 9 мутантов | `pytest tests/test_gl3v_t3_k.py` | 16 passed | 16 passed |
| G4 | R2: каждый порог сдвинут на шаг в обе стороны (12 мутантов); R1c; compare известным ответом; commit tie-break; K-commit; плато: 8 соседей по одной оси | `pytest tests/test_gl3v_t3_rules.py -rx` | 19 passed, 1 xfailed | 19 passed, 1 xfailed |
| G5 | S4: фолды ⊆ {Y−1, Y−2}, PIT выбора HP, LHS известным ответом, crit, S4b = медиана шагов < Y (MT3-10, -11) | `pytest tests/test_gl3v_t3_s4.py` | 9 passed | 9 passed |
| G6 | к2: блоки 22 целиком внутри бумаги, без `np.roll`; перестановка в X и разрушает привязку (MT3-12) | `pytest tests/test_gl3v_t3_perm.py` | 7 passed | 7 passed |
| G7 | fstage.run на заглушке: p к2 = (1 + #)/20, плато R6 = 8 соседей, C2 регистрируется до расчёта; мутанты | `pytest tests/test_gl3v_t3_fstage.py -rx` | 7 passed, 1 xfailed | 7 passed, 1 xfailed |
| G8 | регистрация ДО расчёта (ensure_run), ключ кэша Д5 (spec_sha, code_sha), дефекты кэша | `pytest tests/test_gl3v_t3_reg.py -rx` | 4 passed, 4 xfailed | 4 passed, 4 xfailed |
| G9 | ES-файл со старым именем не перезаписан, файлы по seeds, сканер HAR-J/импорты, граница dev 2022+ | `pytest tests/test_gl3v_t3_files.py -rx` | 3 passed, 1 xfailed | 3 passed, 1 xfailed |
| G10 | реальные ряды (только чтение): даты ≤ 2021-12-31; ES-блок шага Y = год Y−1; результат после регистрации; файлы не старше reg | `pytest tests/test_gl3v_t3_real.py -rx` | 3 passed, 1 xfailed | 3 passed, 1 xfailed |
| G11 | реальный реестр не тронут тестами | `md5 docs/otchety/gl3v/REESTR.csv` до/после | совпало | 74388a24… = 74388a24… |

Закрыто 11 из 11. Дефектов боевого кода — 8 (xfail strict, ниже); метку снять после исправления разработчиком.

## Покрытие мутаций карточки (разд. 6.2)

| МТ | ловит | где |
|---|---|---|
| MT3-01 ES в fit | пересечение fit/ES, `fit_one` D/P | split · `es_in_fit_D` |
| MT3-02 ES с t⁺ > 31.12.(Y−1) | `max t⁺ ES ≤ 31.12.(Y−1)` | split · `es_tp_after_Y` (встроенный assert убран) |
| MT3-03 хвост Y−2 в fit при S5a | `max t⁺ fit ≤ 31.12.(Y−1−k)` | split · `fit_tail_not_purged` |
| MT3-04 `nan_to_num` в S2c | **не покрыто** (нужен `features_all`/pit_v3; реальные NaN читать — вне синтетики) | см. «Не покрыто» |
| MT3-05 мёртвый бэггинг | `config_problems`, все точки LHS с `subsample_freq = 1` | fit · `lhs_freq0` |
| MT3-06 dart без ES | n деревьев = потолок, предупреждение; gbdt `best_iteration` = 1 на шуме | fit |
| MT3-07 K1p по текущему/будущему шагу | известный ответ и PIT | k · `k1p_current_step`, `k1p_future_step`, `k3_future` |
| MT3-08 остатки K после дообучения | f_es равен прогнозу без refit | fit · `es_after_refit` |
| MT3-09 refit без n = best_iteration | spy на `LGBMRegressor.fit` (n, число строк, без ES) | fit · `test_mutant_refit_with_ceiling_caught` |
| MT3-10 фолд S4 видит Y/2022+ | spy фолдов + PIT подмены целей t⁺ ≥ 1.1.Y | s4 · `score_without_tp_mask`, `folds_include_Y`, `…shifted` |
| MT3-11 S4b по шагам ≥ Y | подмена выбора шага 2020 не меняет S4b ≤ 2020 | s4 · `includes_current_step` |
| MT3-12 к2 пересекает бумагу / `np.roll` | блоки целиком, по бумаге | perm · `np_roll`, `across_tickers`, `no_permutation`, `block_1`, `seed_const` |
| MT3-13 порядок столбцов fit/predict | **не покрыто отдельным тестом**: X строится одним `pr[cols]`, один вызов |  |
| MT3-14 сдвиг признаков / будущее | PIT прогноза (D: цели года ≥ Y; P: t⁺ ≥ 1.1.Y) | fit · `fit_with_Y` |
| MT3-15 цель/`rv` из v3 | **не покрыто** (в коде T3 `features="diss"` для цели; v3 подключается только признаками) | |
| MT3-16 знак/exp/ln QLIKE ES | известный ответ `qlike_eval`, `higher_better` | fit · `sign`, `no_exp`, `higher_better`, `s1b_hib` |
| MT3-17 N Холма | **не покрыто**: в коде T3 нет Холма (используется `common.stats`/`reestr.n_program` в отчёте — вне модулей t3) | |
| MT3-18 HAR-J во входе | `assert_no_harj` на 234/242 именах; AST-импорты t3 | files |
| MT3-19 усреднение по seed | `compare`: seeds парные, условие (д) | rules · `test_compare_seed_rule_known` |
| MT3-20 dev ≥ 2022 | `matrix` assert; реальные ряды ≤ 2021-12-31 | files, real |

## Дефекты боевого кода (xfail strict)

1. **Д5, кэш по имени файла** (`stage.ensure_run`, 2 теста spec/code): ряд берётся из кэша по имени `<cfg>.h<h>.s<seed>.parquet`; смена спецификации, HP или `CODE` при том же cfg не даёт промаха (подмена входа при том же ключе). `fit_one`/`run` ничего не сверяют с `params_sha`/`code_sha` в JSON.
2. **Д5, данные не в ключе**: `eng.spec_sha` не содержит хэша `features_all.parquet` (то же замечание, что у T1 про `data_sha`).
3. **Д5, `code_sha` ряда**: JSON `eng.run` хэширует `eng.py + core.py`, но при `kind` (поправка K) ряд зависит и от `post.py`; реестр (`stage.CODE`) хэширует шире.
4. **Перезапись** (№ 174/187): `eng.run(save=True)` молча перезаписывает ряд, ES-файл и JSON того же cfg/seed другой спецификацией. Следствие — «ES-файл со старым именем перезаписан» возможен при любом повторе имени. (Тест ES-файла по seeds и защиты старого имени `<cfg>.h<h>.es.parquet` проходит.)
5. **Регистрация T3.C1 после расчёта** (`fstage.run`): контроль к1 считается и пишется (`post.control_c1`, `to_parquet`) до `reestr.register("T3.C1")`; на реальных данных файлы `T3.C1.h{1,5,22}.s0.parquet` старше строки `reg` (h=1: 16:42:03 < 16:43:57; h=5: 15:44:41 < 15:46:23; h=22: 16:46:33 < 16:51:08), `reg` и `res` — в одну секунду. Остальные T3-конфигурации с регистрацией — в порядке (тест `test_real_series_not_older_than_registration_except_c1`).
6. **R2 (б), граница −5,0** (минор): карточка «не хуже более чем на 5 %» допускает ровно −5,0, код `> −5.0` отклоняет.

## Замечания разработчику (не дефекты теста)

- Соседи плато (`T3.Fnb.*`, 8 штук) и 19 перестановок `T3.C2p*` не регистрируются отдельными id (карточка: часть T3.F / одна процедура T3.C2) — по протоколу допустимо; в N Холма карточки заложены 81 / 561.
- D-деление (S0, S1a…S2c, K): ES-блок года Y−1 содержит пары с t⁺ в первых h днях года Y, поэтому остатки K1/K5 для D-ступеней не полностью «закрыты» к 1 января Y; P-ступени (S5*) это исправляют. Это карточка (D = как в диссертации), не отклонение кода; эффект не оценивался.
- `s4.register_search` глотает любой `RegistryError` (в том числе недопустимый `h`), а не только дубль.
- Замечание дирижёра о строке 64 `GATES_C1_h5.md` («6 из 7, pending 1» против «G5 закрыт») подтверждено чтением строк 50–70: итоговая строка реестра устарела. Адресовано автору.

## Не покрыто и почему

- MT3-04 (родные NaN в S2c) и MT3-15 (цель из v3): проверка требует чтения `features_all.parquet`/PIT-матрицы с реальными NaN; синтетика не воспроизводит источник. Ближайшее: `stage.nan_of` и `eng.matrix` — проверяются как спецификация/граница, не как доля NaN.
- MT3-13 (порядок столбцов): в `eng` один источник `cols`, расхождение возможно только внешним вмешательством.
- MT3-17: в `models_v2/gl3v/t3/` расчёта Холма нет.
- Независимого пересчёта чисел цикла (D1 F, S4) тестами не делалось — это роль T3-V.

## Отступления

- ↺ GATES размещены внутри этого файла (владение листа — только TEST_C1.md).
- ↺ Реальные ряды проверяются чтением; пересчёт не выполнялся (запись в реестр и ряды запрещена).
- Эквивалентные мутанты не выявлялись (все подложенные ловятся; список — в `MUT`-таблицах тестов).
