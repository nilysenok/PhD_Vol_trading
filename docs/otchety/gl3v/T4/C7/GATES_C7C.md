# GATES — Р5-C7C: оператор S по бумаге, LIN, GBM (`models_v2/gl3v/t4c7/{s_op,lin,gbm}.py`), 29.11.2026

Команды — из корня репозитория, `python3 -m pytest <файл> -q -W ignore`. Без реальных данных, регистрации и счёта.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | П3: mean_{T_i} A = 1 по каждой бумаге на применённом множителе (`apply_s`), ≤ 1e-12; для одной бумаги побитно равно `proc_r_loss.s_final`; общий S это свойство ломает | `tests/test_gl3v_t4c7_c_sop.py` | passed | 7 passed (29.11) |
| G2 | мутант строки применения (нормировка снята / обрезка подменена) виден воротам уровня (класс № 205) | `…sop.py::test_gate_sees_a_broken_application_line_class_205` | passed | в G1 |
| G3 | градиент LIN = конечные разности и = `proc_r_loss.loss_grad` для одной бумаги | `…lin.py::test_gradient_*` | passed | 12 passed (29.11) |
| G4 | известный ответ: w, θ восстановлены; w ∈ [0, 1] (граница при w_true = 1,8 и −0,6); штраф только на θ (не на a_i, w) | `…lin.py::test_fit_recovers_*`, `test_w_is_bounded_*`, `test_penalty_touches_theta_only_*` | passed | в G3 |
| G5 | П1: `zero()` ⇒ h, ln A, ln F − ln F⁰ нули побитно (LIN и GBM) | `…lin.py::test_zero_params_*`, `…gbm.py::test_zero_trees_*` | passed | в G3; 9 passed (gbm) |
| G6 | П4: сдвиг a_i и масштаб F⁰ по бумаге не меняют A (1e-12 / 1e-5 по подгонке) | `…lin.py::test_a_shift_*` | passed | в G3 |
| G7 | PIT через `proc_r`: пул `closed_pool`, порча y при t⁺ > D не меняет прогноз (LIN побитно; `proc_r.fit_month` на панели LIN) | `…lin.py::test_pit_*`, `test_proc_r_*` | passed | в G3 |
| G8 | цель ρ_κ: градиент и гессиан (пол 1e-3) против численных производных; preds LightGBM включает init_score; b_i только в обучении | `…gbm.py::test_grad_hess_*`, `test_objective_*` | passed | в G5 |
| G9 | П2: 0 деревьев ⇒ h = h_LIN побитно; два прогона побитно равны; потоки 2, `deterministic`, seed 42 | `…gbm.py::test_zero_trees_*`, `test_two_fits_*` | passed | в G5 |
| G10 | известный ответ GBM: деревья берут взаимодействие ℓ·z1, LIN — нет; QLIKE после S лучше; больше деревьев — потеря обучения ниже | `…gbm.py::test_trees_learn_*`, `test_more_trees_*` | passed | в G5 |
| G11 | PIT GBM: порча y вне T не меняет прогноз; T ∪ V в подгонке (мутант 16) даёт другое; GBMp — деревья читают `rows_tree` | `…gbm.py::test_pit_*`, `test_gbmp_*` | passed | в G5 |
| G12 | файлы ≤ 200 строк, функции ≤ 40 | `wc -l models_v2/gl3v/t4c7/{s_op,lin,gbm}.py` | ≤ 200 | 59, 159, 80 |

Все 28 тестов: `python3 -m pytest tests/test_gl3v_t4c7_c_*.py -q -W ignore` — 28 passed (29.11).

Не сделано (вне листа): проход по месяцам (K7-9), регистрация (K7-10), счёт. Предупреждения «divide by zero/overflow in matmul» — ложные срабатывания numpy на этой машине (встречаются и в `z @ th` теста с конечными данными).
