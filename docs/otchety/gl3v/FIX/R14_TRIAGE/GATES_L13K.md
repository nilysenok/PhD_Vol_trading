# GATES Л13-К — пометка hp.note T3S2.R2 в FIX_h5.json (03.12.2026)

sha манифеста: до 6228369592cb7fb03dd98e45a86fe222a3237b1e705313472009d085fa61cdd0, после ce66ec7291b674cf5f5f642c5200748e50d1ffd529ebfb88eee5020cbac4f5b5.

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `git diff --stat FIX_h5.json`; JSON без `hp.note` версии T3S2.R2 до (HEAD) и после | 1 insertion, 1 deletion; разобранные JSON равны | 1 строка +/−; `equal_without_note True` |
| G2 | каждое утверждение пометки — строка кода/метаданных | подтверждено | `Us.L4.h5.s{42,43,44}.json`: `spec.hp_by_year` у трёх зёрен равен, годы 2018–2026, `spec.hp` = {}, `spec.boost` = gbdt; `t3s2/spec.py::spec_of` (hp = common → запись 2022 на годы 2017–2026); `t3/eng.py::_params` (make_params → spec.hp → hp_by_year[Y]); `t3/core.py::make_params` (boosting_type, random_state, n_jobs=1, deterministic, force_row_wise); `params_h5.json`: dart, нет subsample_freq, есть max_depth, min_split_gain, n_estimators 634, verbosity |
| G3 | `fix_h_hp.block({T3S2.R2,h5})['note'] == манифест` (в памяти) | True | True; params, sources равны; hp_by_year None |
| G4 | цикл `--check` по 177 модулям после | OK=177 RED=0 | OK=177 RED=0 (до: 177/0; середина, до обновлений: 171/6) |
| G5 | `git diff` без строк sha/времени/git-хэша | пусто | пусто (кроме note и текста генератора) |
| G6 | pytest набор Л13-К | 0 failed | 1134 passed, 22 skipped, 2 xfailed (до обновления fig4: 2 failed — fig4 CLI/mut, закрепление sha TAB3_SNAPSHOT) |
| G7 | `git status` | только владение | см. отчёт |

Обновлены своими командами `--write`: t2019, tab3, cov.build (дважды), otd.build, otd.otchet, svod.build, pres.build, fig4.build. GL2: PIN в `scripts/lib.py` и столбцы sha `CH2_SOURCES.csv`, `CH2_BYLO_STALO.csv` — текстовой заменой (build.py пишет в другую копию `Desktop/Старое`).
