# GATES Л15-К — таблица 2.8: значения HP из блока `hp` метаданных; пины GL2 (03.12.2026)

G1 поля метаданных (s42, `data/regen/gl3v/`):
- UPR8.XG1.I120: cfg{cap 764, hp json, refit 1}, `hp`{max_depth 4, learning_rate 0.0301377, …}, models[].trees = 120 ×5 — блок hp есть.
- UPR8.XG5.I5: cfg{cap 200, hp h0, refit 1}, `hp`{max_depth 1, lr 0.04, …}, models[].trees = 200,200,137,200,200 — блок hp есть.
- UPR8.XG22.L6: cfg{cap 51, hp json, refit 2}, `hp`{max_depth 3, lr 0.00972453, …}, models[].trees = 51 ×3 — блок hp есть.
- UPR10.LG22.T400: cfg{trees 400, refit нет}, блока hp нет, models[].n_trees/trees = 400,400,369,391,400.
- UPR8.LG5.GF175: cfg{n 175, refit 2}, блока hp нет, models[].n_trees = 175 ×5.
Строки до/после — `git diff docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv` (копия «до» в tmp/l15k/2_8_before.csv).

G2 diff 2_8: только строки пяти версий, столбцы actual / actual_source; QLIKE в таблице нет. CHECK: git diff — EVIDENCE: см. ответ.
G3 мутант (tmp/l15k/mut.py): learning_rate XG22.L6 0.00972453 → 0.01972453 в копии — `build.check` непусто (rc≠0); без мутанта пусто.
G4 цикл 177 модулей: «модулей 177, зелёных 177»; GL2 build --check 0 расхождений, inputs_check «sha совпали: да»; untouched_check — после коммита.
G5 pytest r14i_tab28 + t2tab* + cov* + r14_ch2: 172 passed.
G6 git status — collect.py, TAB/CH2 (2_8, SNAPSHOT), COVERAGE (4 md + COV_SNAPSHOT), GL2 (lib.py, CH2_SOURCES.csv), этот файл.
