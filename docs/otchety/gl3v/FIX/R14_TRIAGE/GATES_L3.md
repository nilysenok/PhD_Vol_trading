# GATES_L3 — лист Л3 (тестировщик), 02.12.2026

Файл создан до первой правки; EVIDENCE заполнен после запусков.

## G1. Три теста зелёные
CHECK: `python3 -m pytest -q -p no:cacheprovider "tests/test_gl3v_r13k_harj.py::test_h22_untouched_and_overlay_known_answer" "tests/test_gl3v_r13_otd.py::test_upr11_rows_come_from_series_sources" "tests/test_gl3v_r13_otd.py::test_mutation_upr11_version_not_found_is_refused"`
EXPECT: `3 passed`
EVIDENCE: `3 passed in 2.25s`

## G2. Файлы целиком зелёные
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_r14*.py`
EXPECT: 0 failed, 0 error
EVIDENCE: `56 passed, 104 warnings in 72.91s`

## G3. Воспроизведение A (№ 152) после правки зелёное
CHECK: `PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 python3 -m pytest -q -p no:cacheprovider $(cat docs/otchety/gl3v/FIX/R14_TRIAGE/files_part2.txt) -k test_gl3v_m7_nn`
EXPECT: rc 0, `6 passed`
EVIDENCE: rc=0; `6 passed, 1529 deselected in 26.58s`

## G4. Тест обхода на боевом пути (дочерний процесс, lightgbm / xgboost / оба, обучение m7.nn.train_one; мутант без обхода)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_omp152*.py`
EXPECT: 0 failed
EVIDENCE: `6 passed, 1 skipped in 7.63s` (skip — мутант без обхода: на этой машине в одиночном процессе не падает, rc 0, пометка «наблюдение», как `test_v2_v7_fin2_omp.py`)

## G5. Сканер и мутант «строка удалена»
CHECK: тот же файл, что G4 (`test_every_torch_importing_gl3v_test_file_has_pin_above_import`, `test_scanner_sees_the_known_torch_files`, `test_mutation_pin_line_removed_is_caught`)
EXPECT: 0 failed
EVIDENCE: входят в `6 passed` G4

## G6. Код не тронут
CHECK: `git diff --stat e22f95fd3 -- models_v2 scripts`
EXPECT: пусто
EVIDENCE: вывод пуст

## G7. Файлы с добавленной строкой зелёные по отдельности
CHECK: pytest по каждому из 11 файлов
EXPECT: 0 failed
EVIDENCE: m7_nn 6 passed; m7t_daily 19 passed; m7t_defects 4 passed; m7t_frz 14 passed; m7t_n_a5 13 passed; m7t_nn 10 passed; m7z_mut 7 passed, 1 xfailed; nn3_fit 5 passed; nn3_report 5 passed; proc_r_sber 3 passed; r3t_cli_zapusk 34 passed
