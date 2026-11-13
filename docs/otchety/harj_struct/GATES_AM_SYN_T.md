# GATES_AM_SYN_T — тестировщик листа AM-SYN (13.11.2026)

## T1 — тесты листа проходят на коде автора
CHECK: python3 -W ignore -m pytest tests/test_s18_am_walk.py tests/test_s18_am_walk_pit.py tests/test_s18_am_syn.py tests/test_s18_am_walk_cli.py -q -p no:warnings
EXPECT: все прошли
EVIDENCE: 63 passed in 789.30s с AM_SLOW=1 (код автора после исправления Qo); по умолчанию (хук остановки ≤ 300 с): 60 passed, 3 skipped in 267s — пропущены три теста `--check-pit` (AM-M14, слепой AM-M6, честный), включаются `AM_SLOW=1`

## T2 — мутации (monkeypatch на боевом пути, оригиналы не правятся), каждая ловится
- AM-M6 пул / c, m / блоки («закрыто + 1»): `test_s18_am_walk_pit.py::test_mutation_closed_plus_one_in_{pool,clip_stats,blocks}_is_caught` (AMT, AMX; пул ещё AM, AMP)
- AM-M14 проверка минует `am_walk.walk`: `test_s18_am_walk_cli.py::test_mutation_check_bypassing_walk_is_caught`
- AM-M15 слои над реальной rv: `test_s18_am_walk_pit.py::test_mutation_layers_over_real_rv_is_caught` (+ `test_poisoned_real_rv_does_not_change_output`)
- AM-M16 разное включение: `test_s18_am_walk.py::test_mutation_nan_in_amp_features_is_caught`, `test_same_inclusion_...`, `test_full_walk_75_active_months_and_equal_n_train_in_every_row`
- Z не из `iv_syn.noise` / SeedSequence([20261113, 268, r]): `test_s18_am_syn.py::test_mutation_z_seed_or_noise_kind_is_caught`
- k по прогону вместо g_s: `test_k_is_chosen_by_g_s_before_any_walk`; порог выбора: `test_mutation_selection_threshold_shifted_is_caught`; пороги допуска: `test_admission_known_answers_and_boundaries`
- AM-M8 `--check` пишет: `test_mutation_check_that_writes_a_file_is_caught`
- S-AM получает признаки AMT/AMP (находка 1 проверки): `test_s18_am_walk_feat.py::test_mutation_am_gets_other_kind_features_is_caught`, `test_ctx_features_equal_own_file_columns_bitwise` (7 passed, 1,5 с)
- знак ln F в Qo (найдено тестировщиком, исправлено автором): `test_mutation_sign_of_ln_f_in_oracle_is_caught`, `test_one_rep_oracle_q_is_qlike_of_true_f_star`
EVIDENCE: все мутации ловятся в T1 (63 passed); до исправления Qo оракульный тест падал (Qo = 389,84 против 0,2427)
