# GATES_B10_IMPL2_T — S-B10-IMPL-2, тесты (тестировщик, 12.11.2026, 17:05 по `date`)

Тесты: `tests/test_s18_b10_walk.py`, `_pit.py`, `_mut.py`, `_mut2.py` (+ средства `_h.py`, `_h2.py`). Подмены — `monkeypatch` на боевой путь `b10_walk` / `b10_walk_m` / слои в процессе теста (отдельная копия `models_v2/` не нужна: файлы автора не менялись; `<scratchpad>/b10_mut2/` — только скрипты замера времени).
Мутация «поймана» = тест `tN_…_is_caught` проходит: честный детектор чист (`test_s18_b10_walk*.py`), на мутанте — непуст. Запуск гейта Tk: `python3 -m pytest tests/test_s18_b10_walk_mut.py tests/test_s18_b10_walk_mut2.py -q -k "<tk>"`. Сводный прогон 12.11 17:04: `python3 -m pytest tests/test_s18_b10_walk*.py -v` → `53 passed in 107.14s`.

| id | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| T1 | `python3 -m pytest tests/test_s18_b10_walk*.py -q` | все прошли на реализации автора | 53 passed (Н1–Н4, Н6, состояние, PIT пяти видов, выборки/ω/c/m, правило, G, SC, включение 75/100, сборка, рестарты, возобновление, ключ) |
| T2 | `… -k t2a` | «закрыто + 1» (`closed_date = d`) в пуле ловится (PIT и выборки, b10 и b10f) | `test_t2a_closed_plus_one_in_pool_is_caught PASSED` |
| T3 | `… -k t3` | № 102: π^base по паре t⁺ = d + 1 (`E1.closed_date`) ловится известным ответом на слоях | `test_t3_n102_trust_by_unclosed_pair_is_caught PASSED` |
| T4 | `… -k t4` | № 99: T_b ∋ V_b (R) ловится (выборки b10, b10p) | `test_t4_n99_validation_block_in_training_is_caught PASSED` |
| T5 | `… -k t5` | № 100: финал на P без последних 126 пар ловится (R и SC) | `test_t5_n100_final_without_last_126_pairs_is_caught PASSED` |
| T6 | `… -k t6` | № 101: выбор видит пары t⁺ > D ловится (порча RV) | `test_t6_n101_selection_sees_pairs_after_D_is_caught PASSED` |
| T7 | `… -k t7` | архивное состояние в обучении (b10, b10c, b10f) ловится | `test_t7_archive_state_in_training_is_caught PASSED` |
| T8 | `… -k t8` | контрфактическое состояние над текущим C ловится | `test_t8_counterfactual_state_over_current_c_is_caught PASSED` |
| T9 | `… -k t9` | β обучения архивный; W5 над X1 без π̃ ловятся | `test_t9_beta_archive_and_w5_over_x1_without_pi_tilde_are_caught PASSED` |
| T10 | `… -k t10` | координаты (аналог № 146): состояние по π̃ выпущенного b вместо π^base ловится | `test_t10_coordinates_state_pi_of_issued_b_instead_of_pi_base_is_caught PASSED` |
| T11 | `… -k t11` | нулевого элемента нет в сетке R ловится | `test_t11_zero_element_absent_from_grid_is_caught PASSED` |
| T12 | `… -k t12` | «1 из 3» ловится | `test_t12_rule_one_of_three_is_caught PASSED` |
| T13 | `… -k t13` | SC: T_b ∋ V_b ловится | `test_t13_training_includes_validation_in_sc_is_caught PASSED` |
| T14 | `… -k t14` | валидация в ρ_κ вместо обычной QLIKE ловится (R и SC) | `test_t14_validation_in_rho_kappa_instead_of_ordinary_qlike_is_caught PASSED` |
| T15 | `… -k t15` | ничья — меньший λ ловится (R и SC; № 174) | `test_t15_tie_takes_smaller_lambda_is_caught PASSED` |
| T16 | `… -k t16` | b10 с 2018-07 / b10f с 630 / пул < 630 ловятся числом активных месяцев | `test_t16_wrong_inclusion_b10_from_2018_07_or_b10f_from_630_is_caught PASSED` |
| T17 | `… -k t17` | слой X1 над cfg8 вместо нового C ловится (№ 174) | `test_t17_x1_layer_over_cfg8_instead_of_new_c_is_caught PASSED` |
| T18 | `… -k t18` | у b10s C ≠ rck.C ловится | `test_t18_b10s_c_not_rck_c_is_caught PASSED` |
| T19 | `… -k t19` | ключ `_part` без `b10_layers.py` или `de_e1_state.py` ловится (№ 39 / 69) | `test_t19_part_key_without_b10_layers_or_de_e1_state_is_caught PASSED` |

Закрыто 19 из 19. Ограничения: (1) граница включения 629/630 не проверена точно — на реальном ряду нет месяца с пулом 629 / 630 (627 → 649); ловится сдвиг ≥ 20 пар; (2) мутации — подмены в процессе, не правка текста кода: ошибка, не выражаемая подменой имени модуля (например, неверная константа внутри функции `b10_walk_m`), ловится только косвенно (известные ответы на G, λ, w, выпуск); (3) спецификация 10.3 называет «срез порчи RV V_b» для T_b — проверено инвариантностью подгонок без V_b и структурой выборок.
