# GATES Л16-К3 — таблица 2.8: T2S2.D1 (h5) и T2S4.Kc (h22) — то же обращение, что у T2S5.S1 (03.12.2026)

G1 Прочитаны `data/regen/gl3v/U/T2S2/D1_h5.json` (id `T2S2.D1`, h 5, cfg.refit 1, hp, models[].trees) и `U/T2S4/Kc_h22.json` (id `T2S4.Kc`, h 22 в файле не указан — выведен из имени, cfg.refit 2, hp, trees). К рядам относятся. Правка: две записи в `CFG_SRC` (`t2tab/collect.py`). Было (30 строк): «нет в метаданных» ×16, «фактически деревьев нет данных» ×2, «нет файла метаданных ряда» ×2, actual_source «нет». Стало: HP и деревья — «в таблицу не перенесено; см. метаданные ряда», actual_source — файл, происхождение — строка Л16-К, период: D1 — «раз в год» (cfg.refit 1), Kc — «каждые 2 г.» (cfg.refit 2). Новых чисел нет. Примечание: в метаданных Kc поля h нет — h взят из имени файла и cfg.h = 22.
G2 Оставшихся «нет в метаданных / нет файла / нет данных» в 2_8: 0 (grep). Остались «нет источника: … (искали: …)» (цель/метрика отбора; 20 строк у XGBoost/LightGBM) — с названным поиском; для D1, Kc, S1 grep objective|eval_metric|early_stop по их метаданным пуст, в t2/steps.py только early_stopping_rounds без метрики.
G3 `--check` 177 модулей: «модулей 177, зелёных 177»; GL2 `build.py --check` расхождений 0; `inputs_check.py` rc 0 (42 входа). Пин 2_8 в lib.py → `dba01492d63a4b0e`.
G4 pytest r14i_tab28 + t2tab* + cov* + r14_ch2: 178 passed, 1 skipped, 3 failed — все закрепляют прежнюю строку:
- `test_retrain_period_consistent_with_series_metadata[T2S4.Kc-22]` — ждёт у Kc отсутствия слова «каждые» (прежняя строка «переобучение раз в год»; метаданные дают refit 2);
- `test_qlike_numbers_and_other_tables_equal_commit_4930f746c` — сверка с прежними строками D1/Kc («нет в метаданных»);
- `test_absence_oracle_not_empty_and_catches_mutants` — требует D1/Kc в перечне отсутствий (теперь он пуст).
G5 git status — collect.py, TAB/CH2 (2_8, SNAPSHOT), COVERAGE (4 файла), GL2/scripts/lib.py (+ build.py → GL2-выходы), этот файл.
