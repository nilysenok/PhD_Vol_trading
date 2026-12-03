# GATES Л14-Т — тесты таблицы 2.8 приведены к итоговому состоянию (Л16-К…К3), 03.12.2026

Файл: `tests/test_gl3v_r14i_tab28.py`. Код и материалы не менялись, не коммичено.

G1 период переобучения: `_retr_bad` читает `cfg.refit`/`state.retr` из метаданных (`_meta_paths`: прямые пути `U/T2S4/Kc_h22.json` → 2, `U/T2S2/D1_h5.json` → 1, F2f, F3). CHECK: `pytest -k retrain_period_consistent or retr_oracle_reads` — passed.
G2 допустимое множество против `4930f746c`: `ALLOWED` = 9 версий (R2, GF175, XG22.L6, XG1.I120, XG5.I5, T400, S1, D1, Kc), столбцы только `actual`/`actual_source`; остальное равно базе; F2f и F3 равны базе. CHECK: `-k qlike_numbers` — passed.
G3 общий оракул отсутствия: каждое «нет в метаданных / нет данных / нет файла» и «нет источника … (искали: …)» (16 строк у 8 версий) и «нет» у версии пакета сверяются с ключами метаданных (objective/metric/eval_metric/loss/early_stop/version — не найдены). Перечень фраз вида «нет файла/нет в метаданных/нет данных» пуст — допустимо; непустота — мутантами (G4).
G4 мутанты (monkeypatch/копии строк, боевые файлы не пишутся): «нет файла метаданных ряда» у каждой из 11 версий; «нет в метаданных» в ячейке HP (кроме GF175 и R2 — см. находку); «нет данных» в деревьях; «нет источника» при ключе objective/eval_metric в метаданных и без файла; Kc «раз в год»; D1 «каждые 2 г.»; число и «нет в метаданных» в каждой из 16 нейтральных ячеек каждой из 8 версий; строка вне ALLOWED изменена; у ALLOWED изменён иной столбец.
G5 нейтральные 8 версий выводятся из таблицы (`n_estimators == NEUT`) и равны списку гейтов К…К3; без цифр; actual_source существует. F2f/F3/R2 — значения равны метаданным (деревья 2017–2025, HP F3 из params_h22.json).
G6 CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14i_tab28.py tests/test_gl3v_t2tab*.py tests/test_gl3v_cov*.py tests/test_gl3v_r14_ch2.py` — 198 passed, 0 failed.

## Л17-Т (03.12.2026): оракул источника строк `T3S2.R2` и версий таблицы 2.8

G7 CHECK: `-k "r2_value_reproduced or r2_has_all_15"`. EXPECT: значение каждой из 15 строк R2 воспроизведено заново только из файлов своего `actual_source` (HP — `spec.hp_by_year["2022"]`; деревья — steps; число признаков и КЛ — версия в `FIX_h5.json`; период и split — `state.retr`/`spec.split`; пакет — `lightgbm`). EVIDENCE: 14 passed + 1 xfail(strict).
Первая строка: строка «метрика отбора» R2 — `esy=2` из названного только `params_h5.json` не воспроизводится (блок ES лежит в метаданных ряда/Us.L4, строкой не названных): `xfail(strict)` с причиной, значение не подгонялось.
G8 CHECK: `-k every_named_source_exists`. EXPECT: все файлы `actual_source` всех версий существуют; период переобучения воспроизводится из названного файла. EVIDENCE: passed по всем версиям.
G9 мутанты: источник деревьев R2 → `Us.L4` (по нему 213.333, мин 30, ≠ 251.778) — `test_mutant_r2_trees_source_back_to_us_l4…`; источник HP → `T3S2.R2.h5.s42.json` без `hp_by_year` (все 7 HP) — `…hp_source_without_hp_by_year…`; несуществующий файл (R2 и все версии) и подмена файла периода — `…nonexistent_named_file…`. EVIDENCE: passed.
G10 CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_r14i_tab28.py tests/test_gl3v_t2tab*.py tests/test_gl3v_cov*.py tests/test_gl3v_r14_ch2.py` — 227 passed, 1 xfailed, 0 failed.

Находка: у GF175 метаданные не содержат значений HP (только `cfg.leaves`), у R2 HP лежат в `U/Us.L4.*.json`: мутант «нет в метаданных» в HP-ячейке этих версий файлом версии не опровергается (оракул их не ловит; для GF175 утверждение формально верно). Остальные мутанты пойманы.

## Л18-Т (03.12.2026): тесты приведены к Л18-К/К2/К3 (подписи пути обучения, F3 без ранней остановки)

Код, таблица, материалы не менялись; не коммичено. Расхождений таблицы с кодом/данными не найдено (xfail нет).
G11 допустимое множество против `4930f746c`: ALLOWED + `NARROW` (F2f, F3: только строки «целевая функция», «метрика отбора», столбцы `actual`/`actual_source`); остальные строки F2f/F3 равны базе, обе пары строк действительно изменены. CHECK: `-k qlike_numbers`. EVIDENCE: passed.
G12 оракул подписи пути (`_labels`, `_fn`, AST): функции подписи есть в названных файлах (файл назван в actual_source); обучающая функция версии (R2 `fit_model`, F2f `fit_one`, F3 `fit_noes`) названа и вызывает `LGBMRegressor(...).fit`. CHECK: `-k training_path_cells`. EVIDENCE: 6 passed.
G13 цель: `eng._params` по spec версии (настоящий код): objective нет; metric нет (R2, F2f) либо `'None'` (F3); EPS — из AST названного `.py`, `np.log(… + EPS)` в `matrix`/`matrix2`. Метрика: есть eval_set + `early_stopping(PATIENCE)` ⇒ ячейка называет `l2 (умолчание)`, esy из spec, patience из кода (R2 — ещё `MIN_FIT_DAYS` из eng.py); нет ⇒ «не применяется», без QLIKE/«на блоке ES»/patience, число деревьев = `n_estimators` params_h22.json = `spec.ntrees` метаданных, `noes_spec` читает его (AST).
G14 R2 по частям: HP — годы из `spec_of(state)` при `state.hp = common` из метаданных ряда, `spec.py` назван и `spec_of` существует. `t2tab_r5_gbm`: проверка «QLIKE и NOES» заменена выводом из AST пути обучения.
G15 мутанты: F3 «QLIKE на блоке ES, patience 50» — `test_mutant_f3_old_qlike_on_es_block_patience_50_caught`; F3 с eval_set в коде — `…f3_ast_with_eval_set_demands_es_wording`; подпись R2 «t3/core.py, fit_step» — `…r2_label_back_to_core_fit_step_caught`; EPS «1e-8» — `…r2_eps_1e_8_caught`; годы «2022–2026» и источник HP без файла ряда / без spec.py — `…r2_hp_years_2022_2026_and_source_without_series_file_caught`; деревья F3 ≠ params_h22.json — `…f3_trees_not_equal_params_json_caught`; 378→300 — `test_metric_row_ok_and_mutants_caught`; строка вне допустимого — `test_mutant_fifth_version_row_changed…`.
G16 CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_r14i_tab28.py tests/test_gl3v_r14h_fixh5_note.py tests/test_gl3v_t2tab*.py tests/test_gl3v_cov*.py tests/test_gl3v_r14_ch2.py` — 256 passed, 0 failed.
