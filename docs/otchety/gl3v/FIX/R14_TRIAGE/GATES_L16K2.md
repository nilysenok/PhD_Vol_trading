# GATES Л16-К2 — таблица 2.8: T2S5.S1 — то же обращение, что у пяти версий Л16-К (03.12.2026)

Причина: `t2tab/collect.py::xgb_hp` искал `{sid}_h{h}_meta.json`; у T2S5.S1 метаданные лежат в `T2/T2S5.S1_h1_dev_s42.json` (cfg.refit = 1, hp, models[].trees). Правка: запись в `CFG_SRC` (как у GF175); значений HP и деревьев в таблицу не вносится.

G1 перечень версий таблицы 2.8 (11) и поиск `find data/regen/gl3v -name "<sid>*"`:
- LightGBM: T3c5.F2f h1, T3c3.F3 h22 — значения из метаданных, утверждений об отсутствии нет; T3S2.R2 h5 — не менялась; UPR8.LG5.GF175 h5, UPR10.LG22.T400 h22 — уже «не перенесено» (Л16-К).
- XGBoost: UPR8.XG1.I120, UPR8.XG5.I5, UPR8.XG22.L6 — уже «не перенесено» (Л16-К).
- T2S5.S1 h1: найдено `T2/T2S5.S1_h1_dev_s42.json`, `…_h1_add_s42.json`, `…_h5_dev_s42.json` (+ parquet) — ИСПРАВЛЕНО (15 строк: 8 HP/деревья → «в таблицу не перенесено; см. метаданные ряда», `actual_source` → файл, происхождение → строка Л16-К, период — cfg.refit = 1 «раз в год»).
- T2S2.D1 h5: `find -name "T2S2.D1*"` — пусто (по критерию задания файла нет); но есть `U/T2S2/D1_h5.json` с `id: T2S2.D1` (hp, models[].trees, cfg.refit=1) — он же в `FIX_h5.json` hp.sources. НЕ менялась: оракул теста (`_meta_files`: `*/{sid}[._]*.json`) считает отсутствие верным. Вопрос дирижёру.
- T2S4.Kc h22: `find` пусто; есть `U/T2S4/Kc_h22.json` (`id: T2S4.Kc`, cfg.refit = 2, hp, trees) — то же, НЕ менялась. Вопрос дирижёру.
Строки до/после S1 — `git diff -- TAB/CH2/2_8_gbm.csv` (были «нет в метаданных» ×7, «фактически деревьев нет данных», «нет файла метаданных ряда», actual_source «нет»).

G2 оставшиеся «нет файла метаданных ряда»/«нет в метаданных»/«нет данных»: только T2S2.D1 h5 и T2S4.Kc h22 (см. G1).
G3 мутант (`tmp/l16k2/mut.py`): CFG_SRC без T2S5.S1 → `build.check` непусто (rc 1); без мутанта пусто.
G4 цикл `--check` — см. отчёт; GL2 `build.py --check` 0 расхождений, `inputs_check.py` rc 0.
G5 pytest r14i_tab28 + t2tab* + cov* + r14_ch2: 182 passed, 1 failed — `test_absence_oracle_not_empty_and_catches_mutants` (утверждает `T2S5.S1 in _ABS_VERS` и ≥ 9 замечаний — после исправления невозможно; нужна правка теста сверх разрешённой).
G6 `git status` — collect.py, TAB/CH2 (2_8, SNAPSHOT), COVERAGE, GL2 (lib.py, CH2_SOURCES.csv), тест r14i_tab28, этот файл.
