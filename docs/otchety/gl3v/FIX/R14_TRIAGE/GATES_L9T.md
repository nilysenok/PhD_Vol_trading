# GATES — лист Л9, раздел Т (тестировщик), 03.12.2026

G1 CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14b_hjx.py -W ignore`
EXPECT: 0 failed; красный после кодера (`test_t35_harj_row_is_exact_and_simple_is_separate`) — закрепление прежней раскладки (строка простой на h22 в 3.5, толкование (144)(а) её исключает), переведён без потери силы
EVIDENCE: 12 passed → после правки 12 passed (тест переименован `…_on_h1_h5_only`; добавлены 3 мутанта 3.5).

G2 CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14f_l8.py -W ignore`
EXPECT: 0 failed; оракул чисел простой — ряд роли simple из `FIX_h*.json`, посчитан в тесте (parquet → QLIKE, М17, D1, RMSE, MAE на общих ключах), не функциями `tab3/simple.py`, `pres/simple.py`
EVIDENCE: 19 passed (два файла вместе: 31 passed, 0 failed).

G3 мутанты (все исполнены monkeypatch/подменой текста, восстанавливаются): простая на h22 в 3.5 (`test_mutation_t35_simple_row_on_h22_is_caught`); число точной под простой в BLOCKS В2–В6 (`test_mutant_blocks_exact_number_under_simple_label_h1_h5_is_caught_by_oracle_and_check`, `test_mutant_blocks_built_from_exact_row_is_caught`); число точной под простой в 3.6, графике, статусе слайда 7 (`test_mutants_slide7_exact_number_under_simple_label_chart_table_status_are_caught`, `test_mutant_slide7_build_refuses_exact_number_under_simple_label[…]`).
EVIDENCE: все падают на мутанте (assert в самих тестах), проходят на честной сборке.

G4 CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14*.py tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_svod*.py tests/test_gl3v_tab3*.py tests/test_gl3v_pres*.py -W ignore`
EXPECT: 0 failed
EVIDENCE: 284 passed, 0 failed, 2 skipped (378 с).

G5 `git status`: изменены только `tests/test_gl3v_r14b_hjx.py`, `tests/test_gl3v_r14f_l8.py`; добавлен этот файл.
