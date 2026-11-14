# GATES — AMD-T1 (тестировщик): `tests/test_s18_amd_world.py`, `tests/test_s18_amd_walk.py` (+ помощник `tests/test_s18_amd_h.py`), 14.11.2026

Мутанты — копии модулей (загрузчик с подменой строки или полная копия) в scratchpad `<sp>/amd_mut_t1/<мутант>/`, подключение `AMD_MUT_DIR=<каталог>`; `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad`.

### GT1.1 — тесты проходят на боевом коде
CHECK: `python3 -W ignore -m pytest tests/test_s18_amd_world.py tests/test_s18_amd_walk.py -q -p no:cacheprovider`
EXPECT: passed, 0 failed, код 0
EVIDENCE: `38 passed in 31.85s` (world 19, walk 19); порядок walk → world и вместе с `tests/test_s18_am_walk_feat.py` — `45 passed`; сторож pandas после модуля снимается

### GT1.2 — мутации пойманы (`AMD_MUT_DIR=<копия> python3 -W ignore -m pytest <файл> -q -k mut --tb=no -p no:cacheprovider`)
EXPECT: каждый мутант роняет ≥ 1 тест
EVIDENCE (мутант → упавшие тесты):
- М1а (guard.install — no-op + окно с rv) `m1a_guard_off` → 7 failed: `test_mut_m1a_guard_default_columns…`, `test_mut_m1a_real_world_reads…`, `test_mut_m1b_layers…[AM|AMT]`, `test_mut_m1c_ctx_never_calls…`, `test_mut_m6…[mem|null]`
- М1а′ (только сторож: фильтр rv снят) `m1a_guard_only` → 1 failed: `test_mut_m1a_guard_default_columns_without_rv_and_explicit_rv_refused`
- М1б (rv окна ≠ Y) `m1b_y_not_substituted` → 3 failed: `test_mut_m1b_layers_receive_synthetic_y_not_file_rv[AM|AMT]`, `test_mut_m1c_ctx_never_calls…`
- М1в (ctx через `am_walk.ctx`; полная копия `m1c_full`) → `test_mut_m1c_amd_sources_do_not_import_forbidden_entry_points` (AST: `['am_walk.ctx']`); загрузчик `m1c_am_walk_ctx` → 6 failed (в т. ч. `test_mut_m1c_ctx_never_calls…` — бомба; статический тест на нём слеп: источник — загрузчик, не код — артефакт способа подмены, закрыт полной копией)
- М6а (чужой seed 269) `m6a_foreign_seed` → 2 failed: `test_mut_m6_noise_from_iv_syn_noise_with_declared_seed[mem|null]`; М6б (свой шум) `m6b_own_noise` → те же 2
- М2а (L1 с λ = 1e-3) `m2a_l1_lam` → 3 failed: `test_mut_m2_steps_table…`, `test_mut_m2_fit_r_receives_declared…`, `test_mut_m2_fixed_step_known_answer…[L1]`
- М2б (L2 с plain) `m2b_l2_plain` → 3 failed: те же + `[L2]`
- М2в (P1 с правилом) `m2c_p1_rule` → 3 failed: таблица, fit_r, `[P1]`
- М2г (боевой путь берёт другое λ для L1 при верной таблице) `m2d_path_ignores_table` → 2 failed: fit_r, `[L1]`
- М9а (choose_tie игнорирует `decide`) `m9a_ignores_decide` → 3 failed: `test_mut_m9_choose_tie_with_battle_decide…all_active_months`, `test_mut_m9_month_tie…`, `test_mut_m9_choose_tie_uses_the_given_decide`
- М9б (c, m по P вместо T_b) `m9b_cm_from_pool` → те же 3
- М3а (L3 с rule "single") `m3a_l3_single` → 3 failed: fit_r, `test_mut_m3_l3_month_equals_r_walk_fit_month_bitwise`, `test_mut_m3_l3_full_walk_equals_prior_walk_variant…`
- М3б (RW.MIN_W = 1 глобально) `m3b_min_w1` → 1 failed: `test_mut_m3_protocol_constants_and_two_of_three_known_answer` (сравнение с боевым `fit_month` слепо к глобальной подмене — закреплено константами и известным ответом правила)

### Реестр
закрыто 2 из 2 (GT1.1, GT1.2); ABANDON: 0
