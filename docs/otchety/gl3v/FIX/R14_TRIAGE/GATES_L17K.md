# GATES Л17-К — таблица 2.8, LightGBM h5 `T3S2.R2`: `actual_source` строк (03.12.2026)

Подтверждено чтением: `collect.py::_state_source` ставил `hp_src` = `Us.L4.h5.s42.json`, `t_hp.py::t28` приписывал его всем строкам. Деревья: среднее по 9 шагам dev (2017–2021: 230,230,330,330,276) + full (2022–2025: 276,131,131,332) = 251,778 (мин 131, макс 332); в `Us.L4` — 213,33.

G1 строка R2 → значение ← фактический файл; названный до → после
- 7 строк HP (num_leaves…reg_lambda) ← `spec.hp_by_year["2022"]` из `Us.L4.h5.s42.json`; `Us.L4` → `Us.L4` (верно, не менялось)
- n_estimators 251.778 ← steps dev+full ряда R2; `Us.L4` → `T3S2.R2.h5.s42.json; T3S2.R2.full.h5.s42.json` (исправлено)
- число признаков 23 ← `n_inputs` манифеста `FIX_h5.json`; dev-json → `FIX_h5.json` (исправлено)
- калибровка KL1 ← `kl` манифеста; dev-json → `FIX_h5.json` (исправлено)
- целевая функция ← код `t3/core.py` и `params_h5.json` (objective/metric не заданы); dev-json → `moex_volatility/models/lightgbm/params_h5.json` (исправлено)
- метрика отбора ← код + `params_h5.json`; dev-json → `params_h5.json` (исправлено)
- окна/переобучение ← `spec.split` из `Us.L4` и `state.retr` из dev-json; dev-json → `dev-json; Us.L4` (исправлено)
- происхождение ← `state.hp` dev-json и `spec.hp_by_year` `Us.L4`; dev-json → `dev-json; Us.L4` (исправлено)
- версия пакета 4.6.0 ← `lightgbm` dev-json; dev-json → без изменений
Правка: `t2tab/collect.py` (`row_src` в `_state_source`), `t2tab/t_hp.py` (чтение `row_src`). Значения не менялись.
G2 `git diff 2_8_gbm.csv`: 7 строк R2 (изменён только последний столбец-источник); `actual` и остальные строки не тронуты. Пересборка: `t2tab.build --write`, `cov.build --write`; пин 2_8 в `GL2/scripts/lib.py` → `d9fd3c1f241377ca`; GL2 `build.py` (штатно, без флагов) → `CH2_SOURCES.csv`.
G3 мутант (`row_src["n_estimators"] = us`, т.е. прежний источник) → `t2tab.build --check` rc 1; честный код rc 0 (файл восстановлен, diff с копией пуст).
G4 `--check` 177 модулей: «модулей 177, зелёных 177»; GL2 `build.py --check` расхождений 0; `inputs_check.py` rc 0.
G5 pytest r14i_tab28 + t2tab* + cov* + r14_ch2: 198 passed, красных 0.
G6 `git status`: collect.py, t_hp.py, TAB/CH2 (2_8, SNAPSHOT), COVERAGE (4 файла + снимок), GL2 (lib.py, CH2_SOURCES.csv), этот файл.
