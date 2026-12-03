# GATES Л14-К — таблица 2.8, строки LightGBM h5 (`T3S2.R2`, `UPR8.LG5.GF175`), 03.12.2026

Причина: `t2tab/collect.py::LGB_BASE` не содержит `T3S2.R2` ⇒ `lgb_hp` отдавал «нет файла метаданных ряда», `hp = {}`; `t_hp._extra` писал литерал «шаг — один год (переобучение раз в год)» для всех рядов. Метаданные `data/regen/gl3v/T3/T3S2.R2.h5.s42.json` (и `.full.`): `state = {hp: common, retr: 2}`, шаги 2017 = 2018 (230), 2019 = 2020 (330), 2023 = 2024 (131) — переобучение раз в 2 года; HP — `spec.hp_by_year["2022"]` ряда `Us.L4.h5.s42.json` на все годы (`t3s2/spec.py::spec_of`, `hp == "common"`).

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | строки 77–90 `2_8_gbm.csv` до и после (`git diff`) | до: «нет в метаданных / нет данных / нет файла метаданных ряда / раз в год»; после: значения из метаданных, «переобучение каждые 2 г.» | закрыт: 15 строк R2 и 15 строк GF175 изменены; значения HP совпали с `VOSSTANOVLENIE.md` разд. 2 (num_leaves 8, lr 0.0276977, min_child_samples 43, subsample 0.758212, colsample 0.527816, alpha 0.0936203, lambda 0.00374932); n_estimators «среднее 251.778 (131…332)» = 2266/9 шагов 2017–2025 по `steps[].n_trees` dev + full s42 |
| G2 | `snapcmp.py`: изменились только `hp` (2 ряда) и `pins_soft`; `git diff` CH2 | только R2 и GF175; QLIKE не менялись (блок `fix` снимка равен) | закрыт: changed keys ['hp','pins_soft'], rows ['T3S2.R2','UPR8.LG5.GF175'], `pins_hard` равны |
| G3 | мутанты в копиях `tmp/l14k/m1..m3`: retr читается как 1 (`t_hp`); R2 убран из `STATE_SRC` (`collect`); retr в `collect` = 1 | `t2tab.build --check` rc ≠ 0 | закрыт: rc 1, 1, 1; контроль без мутации rc 0. Для m2/m3 в `build.check` добавлена `hp_recount` (пересборка строк HP из метаданных, если файлы метаданных не переизданы) — иначе `--check` по снимку collect не видит |
| G4 | `--check`: t2tab.build, cov.build, fig4.build, tab3, svod.build, pres.build, otd.build, otd.otchet; GL2 `build.py`, `inputs_check.py` | rc 0 | закрыт: все 0 (cov — после `--write`); GL2 PIN 2_8 обновлён, `build.py`/`inputs_check.py` rc 0; `untouched_check.py` rc 1 только пока `2_8_gbm.csv` не закоммичен («изменённых файлов вне GL2/: 1»); все 177 модулей `scripts/gl3v_check_moduli.txt`: 177 зелёных |
| G5 | pytest `t2tab*`, `r14*`, `cov*` | 0 failed | закрыт: 274 passed |
| G6 | `git status` | только владение | закрыт (см. отчёт) |
