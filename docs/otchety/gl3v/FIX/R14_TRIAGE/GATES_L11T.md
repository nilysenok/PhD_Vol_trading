# GATES_L11T — тестировщик, лист Л11 (03.12.2026)

Находок по коду нет. Файл теста: `tests/test_gl3v_r14g_c1h5.py` (16 тестов). Оракул — прямое чтение `FIX_h5.json` и `UPR11/decisions_HJ5.json`.

- G1. Строка `UPR11.HJ5.C1` h5 ровно одна, роль «минимальная, коэффициенты фиксированы», пометка «не заменяет рекомендованную», dev/full/признаки/параметры = манифест/решение (0,3847 / 0,6890 / 2 / 3); рекомендованная на h5 — `UPR11.HJ5.S1`. CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_r14g_c1h5.py`. EXPECT: 16 passed. EVIDENCE: 16 passed.
- G2. Остальные строки OTD_HARJ.csv равны `24e99fa41` (+1 строка). EVIDENCE: тест `test_other_rows_and_targets_unchanged_against_base` passed.
- G3. Мутанты (строки): потеря, «рекомендованная», числа S1, C1 на h1/h22, нет пометки — `test_row_mutants_caught[*]` (6). Мутанты (источник): удалена C1, role simple+recommended, число S1, C1 в FIX_h1/h22 — `test_source_mutants_caught`. EVIDENCE: passed.
- G4. Стык: оба вызывающих получают `dec` одного состава (7); мутант «короткий кортеж» ловится по составу (`test_short_tuple_mutant_caught_by_composition_not_only_crash`) и `otchet.cmd_check` ≠ 0. EVIDENCE: passed.
- G5. `otd.otchet --check` на боевом дереве rc 0 (`test_otchet_check_live_tree_rc0`, без записи). EVIDENCE: passed.
- G6. Широкий набор: `pytest -q -p no:cacheprovider tests/test_gl3v_r14*.py tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_svod*.py tests/test_gl3v_tab3*.py tests/test_gl3v_pres*.py tests/test_gl3v_otd*.py` — 418 passed, 9 skipped, 1 xfailed, 0 failed. EVIDENCE: закрыт.

- G7. Статус цели HAR-J на h1, h5, h22 (OTCHET_R14.md, OTD/OTD_T1.md, SVOD/SVOD.md, SVOD/STATUSY.csv) равен базе `24e99fa41`; статус h5 выводится из числа рекомендованной версии `UPR11.HJ5.S1` (0,6324) против цели 0,740 (`SVOD/TSELI.csv`), не из C1. CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_r14g_c1h5.py tests/test_gl3v_r14d_harj.py tests/test_gl3v_r13k_harj.py`. EXPECT: 0 failed. EVIDENCE: 45 passed (`test_harj_goal_status_unchanged_against_base[4 файла]`, `test_status_text_mutant_caught_by_base_comparison`, `test_h5_status_derived_from_recommended_not_from_c1`).

Закрыто 7 из 7.
