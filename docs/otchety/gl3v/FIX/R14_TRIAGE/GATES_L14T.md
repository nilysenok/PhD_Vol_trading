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
