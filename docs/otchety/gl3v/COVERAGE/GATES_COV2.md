# GATES_COV2 — лист Р4-COV2 (Ж-314, волна 4f, 28.11.2026)

Задание: `docs/zadaniya/2026-11-28_gl3v_k4.md`, лист Р4-COV2. Блок: п. 4.1, 18, 19, 20; толкования (47), (59), (63)–(66).

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Итоговые материалы читаются со снимком sha; `--check` сверяет входы со снимком `COV_SNAPSHOT.json` | `python3 -W ignore -m models_v2.gl3v.cov.build --check` | rc 0, «сверка ок» | rc 0, «сверка ок» (после `--write`, 13:5x); тест `test_snapshot_detects_changed_input_and_new_file` |
| G2 | Статистика — из `STAT/FINAL_ZH1.csv` и `FINAL_ZH5.csv`, не из `DM_TEKUSHCHIE.csv` | `pytest tests/test_gl3v_cov_final.py` | зелёные, мутант «DM не из FINAL» пойман | 51 passed (cov + zapusk_zam); `test_mutant_dm_not_from_final_is_caught`, `test_dm_comes_from_final_zh1_not_from_dm_tekushchie` |
| G3 | Гибрид h5/h22 — «резерв», не достижение; числа — из `T4/C4/C4_FULL.md` | `pytest tests/test_gl3v_cov_final.py tests/test_gl3v_cov_cells.py` | зелёные, мутант «резерв засчитан гибриду» пойман | зелёные; `test_mutant_reserve_counted_as_hybrid_is_caught`, `test_mutant_reserve_counted_as_finished_is_caught` |
| G4 | `COVERAGE/STATUSY.csv`: 7 моделей × 3 h, у каждого статуса определение со ссылкой на пункт блока; мутант «статус без определения» | `pytest tests/test_gl3v_cov_status.py` | зелёные | зелёные; `test_mutant_status_without_definition_is_caught`, `test_mutant_empty_definition_is_caught` |
| G5 | Строки «нет: будет после итогового прогона full» заменены фактическим статусом (имена `TAB_ITOG_<н>.*`, `FIG_ITOG_<н>.*`, `TAB/CH2/*`, слайды из `PRES/`) | `pytest tests/test_gl3v_cov_matrix.py` | зелёные | зелёные; `test_no_stale_will_be_after_final_run` |
| G6 | Счётчики п. 18 пересчитаны, видны «было → стало» | `--write`, чтение `TSELI_12.md` | восемь строк | восемь строк; было → стало — в отчёте дирижёру |
| G7 | `--check-known` | `python3 -W ignore -m models_v2.gl3v.cov.build --check-known` | rc 0 | rc 0 |
| G8 | `svod.build --check` зелёный (svod не правился) | `python3 -W ignore -m models_v2.gl3v.svod.build --check` | rc 0 | rc 0, «сверка ок»; `--check-known` 26 из 26; `test_gl3v_svod_povtor.py` 9 passed |

Запреты соблюдаются: `.env`, `test_locked/`, `data/fwd*`, `data/dre_fwd/` не читаются; реестр, журнал запусков, `M17_ALL.csv` не читаются (класс № 178/215).
Нарушение формы (раскрыто): при разборе входов я пользовался `python3 -I - <<EOF` (heredoc) для чтения JSON/CSV и один раз правил `src.py` скриптом, а не Edit; файл затем сверен, дальнейшие правки — только Edit/Write.

---

# GATES_COV3 — лист Р4-COV3 (матрица читает `VERIFY_STATUS_ITOG.csv`, 28.11.2026)

Задание дирижёра: итоговые таблицы 3.1–3.9, рисунки 3.1–3.9 и гибрид теста 2019 проверены («воспроизведено»); счётчики 6–8 пересчитать по снимку sha. Блок: п. 18 (счётчики), п. 26 (материалы «готовы» ≠ «исследование завершено»). Гейты записаны до первой правки. Владение: `models_v2/gl3v/cov/*`, `docs/otchety/gl3v/COVERAGE/*`, `tests/test_gl3v_cov_verify*.py`; `VERIFY_STATUS_ITOG.csv` — только чтение.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| H1 | «Готов» = итоговый файл есть, его sha256 = sha последней строки объекта с вердиктом «воспроизведено», числа восстановлены или расхождение объяснено; определение строкой со ссылкой на п. 18 и п. 26 в `TSELI_12.md`, `DISSERTATION_COVERAGE.md`, `STATUSY.md` | `pytest tests/test_gl3v_cov_verify.py` | зелёные | 15 passed (оба новых файла); `test_definition_with_block_references_is_printed_in_all_reports`, `test_real_counts_6_7_8` |
| H2 | Снимок: `VERIFY_STATUS_ITOG.csv` входит в `COV_SNAPSHOT.json`; изменение файла проверки после `--write` — отказ `--check` | `pytest tests/test_gl3v_cov_verify.py -k snapshot` | зелёные | passed; `test_itog_file_is_in_snapshot_and_change_is_refused` |
| H3 | Слайды: статус по `PRES/SLAJD_*.md`; строки проверки слайда нет — «нет независимой проверки», не «готов» | `pytest tests/test_gl3v_cov_verify_slides.py` | зелёные | 5 passed; `test_no_check_row_is_not_ready`, `test_real_slides_have_no_independent_check_and_none_is_ready` |
| H4 | Мутанты пойманы: «файл изменён после проверки засчитан», «вердикт „расхождение“ засчитан», «первая строка объекта вместо последней» | `pytest tests/test_gl3v_cov_verify*.py -k mutant` | зелёные | passed; мутанты: `test_file_changed_after_check_waits_and_mutant_is_caught`, `test_discrepancy_verdict_not_counted_and_mutant_is_caught`, `test_last_row_wins_and_first_row_mutant_is_caught`, `test_mutants_change_real_counts` (на реальных данных) |
| H5 | `cov.build --write`, затем `--check` и `--check-known` | три команды | rc 0 | `--write` rc 0; `--check` «сверка ок» rc 0; `--check-known` rc 0 |
| H6 | `pytest -q tests/test_gl3v_cov_*.py`; тесты, закрепляющие прежние счётчики, перечислены, не правятся | pytest | 57 passed (28.11, тестировщик). Было 52 passed, 5 failed (закреплённые прежние значения); переписаны ожидания: `test_gl3v_cov_cells.py::test_matrix_separates_readiness_and_scientific_goal` (3.7 «готова», цель отдельно, слайды 0 из 10); `test_gl3v_cov_matrix.py::test_independent_check_from_verify_status_itog`, `::test_figures_ready_by_verify_status_itog` (9 из 9 выводятся из реестра и sha файлов), `::test_real_slides_read_pres_files_without_independent_check`, `::test_slide_ready_only_with_status_and_verified_registry_row` (синтетический реестр: нет строки / sha совпал / sha изменён / «расхождение»). Дефектов кода не найдено. |
| H7 | Счётчики 1–8 «было → стало» | чтение `TSELI_12.md` | восемь строк | 1: 6/12 → 6/12; 2: 0/12 → 0/12; 3: 10/21 → 10/21; 4: 1/9 → 1/9; 5: 3/9 → 3/9; 6: 1/9 → 9/9; 7: 0/9 → 9/9; 8: 1/10 → 0/10 |

---

# GATES_SVODb — лист Р4-SVODb (Ж-314, волна 4g, 28.11.2026)

Задание: `docs/zadaniya/2026-11-28_gl3v_k4.md`, лист Р4-SVODb. Толкования (47), (59), (63), (67), (68), (69); блок п. 8. Гейты записаны до первой правки.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| S1 | SVOD: гибрид h22 — «резерв = LightGBM», М17 0,9280 из `T4/C4/C4_FULL.md` (было HAR-J 0,9137 из `C2H22_FULL.csv`); h5 и h1 числа прежние | `svod.build --write`, строка «Гибрид h=22» в `SVOD.md` | в строке «0,928», «резерв = LightGBM», нет «HAR-J FINAL» | rc 0; `SVOD.md` строка 32: «0,928 (резерв = LightGBM T3c3.F3, КЛ0 (F ≡ B0 цикла 4 …))», М17 0,9280, +32,57 %, источник `C4_FULL.md`; h5 0,611 и h1 0,348 прежние |
| S2 | Мутант «резерв h22 = HAR-J» (разбор C4 берёт сильнейшую модель, а не `**резерв = …`) ловится самопроверкой | `svod.build --check-known` | rc 0, мутант пойман | rc 0, «мутантов поймано 26 из 26», `known_k4._hyb_c4`: известный ответ LightGBM 0,928 (мутант «сильнейшая модель HAR-J» его не пропускает), неопознанный резерв, нет раздела h |
| S3 | S в SVOD и главной таблице — по рекомендованной версии действующего FIX: HAR-J h1 `T1S.S1` (22,2), LightGBM h5 `US.L4` (20,9); остальные S без изменений | `cov.build --write`, `TSELI_12.csv`; таблица S в `SVOD.md` | 22,2 и 20,9; прочие 10 ячеек как до листа | `TSELI_12.md`, `SVOD.md`: HAR-J h1 0,3733 (T1S.S1) S 22,2; LightGBM h5 0,6328 (US.L4) S 20,9; остальные не изменились; `cov.build --check-known` проверяет `rec_id` |
| S4 | GJR, LSTM, GRU: статус по (69) выводится из таблицы семи пунктов `M7/ZAKRYTIE.md` и живой проверки заморозки; пункт с «нет» даёт «проводится проверка: <пункт>» | `cov.build --write`, `STATUSY.csv` | у каждой из 9 строк статус и основание с номерами пунктов и оговорками | `STATUSY.csv`: 9 строк «завершена без циклов, заморожена»; оговорки: GJR — 4, 5; LSTM, GRU — 3, 4, 5; заморозка GJR_FREEZE_R3 (e6c0b2d7), NN_FREEZE_R3 (f0545341), `--check` зелёный; `cov.build --check-known` — синтетика `_m7` (пункт «нет» → «проводится проверка: пункт N», красная заморозка → пункт 6, «не воспроизведено» → пункт 5, «совпало» → отдельное основание) |
| S5 | Обозначение «совпало» у LSTM и GRU исправлено в сводке (проверка по `M7/NN_CLOSE.md`) | `grep` по `SVOD.md`, строки LSTM/GRU | нет «совпало с печатью» у LSTM, GRU | `SVOD.md` строки 14–19: «не воспроизведено: исходный запуск не найден, 3910 строк вместо 4284»; «совпало» остаётся у GJR (D1 печатного ряда = печать) и гибрида h22 |
| S6 | Все проверки зелёные | `svod.build --check`, `--check-known`, `cov.build --check`, `--check-known` | rc 0 | все четыре rc 0 после `--write` обоих (28.11) |
| S7 | Тесты с закреплёнными 22,0 / 19,1 / HAR-J-резервом h22 перечислены для тестировщика | `grep` по `tests/test_gl3v_{svod,cov}*` | перечень в ответе дирижёру | перечень в ответе (5 тестов в 3 файлах + `test_waiting_cells_are_shown_not_hidden` — не мой, от TAB3c) |
