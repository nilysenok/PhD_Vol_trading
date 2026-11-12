# GATES — S-B10-EVAL-1/2, тесты (тестировщик), 12.11.2026

Тесты: `tests/test_s18_b10_eval_fx.py` (общие входы), `test_s18_b10_eval_chk.py`, `test_s18_b10_eval_key.py`, `test_s18_b10_comp.py`, `test_s18_b10_doc.py`. Код авторов (`models_v2/`) и таблицы не менялись; тесты пишут только в tmp, боевые файлы читают.
Мутации — двух видов: (а) настоящая функция подменена через `monkeypatch` внутри теста либо испорчена таблица; (б) мутант в исходнике в копиях `<scratchpad>/b10_mut4/m1…m12/` — прогон всего набора, ниже имена упавших тестов.

## T1 — набор целиком
CHECK: `python3 -m pytest tests/test_s18_b10_eval*.py tests/test_s18_b10_comp*.py tests/test_s18_b10_doc*.py -q`
EXPECT: все прошли
EVIDENCE: `50 passed` (17:25).

## T2 — мутации 10.5 (EVAL-1), по списку
Каждая: тест падает на мутанте (вид «а» — внутри теста; вид «б» — копия исходника).
- T2.1 обрезка дат в основном Δ — `test_mut_trimmed_dates_in_main_delta_caught` (а: `T.table`/`T.stats` на срезе 44 дат → `n ≠ 2198`, «обрезка»).
- T2.2 QLIKE окна как среднее годовых (№ 160) — `test_mut_qlike_mean_of_annual_means_caught_n160` (а).
- T2.3 база процентов H-B10a не S-RCK; H-B10a против W5-G — `test_mut_hb10a_base_not_rck_and_vs_w5g_caught` (а: `GD.RK = "W5-G"` + порча значения и таблицы).
- T2.4 H-B10b против W5-G вместо S-B10P — `test_mut_hb10b_vs_w5g_instead_of_b10p_caught` (а: `GD.BP = "W5-G"`); (б) m11: `passed=q[B] < q["W5-G"]` → упали `test_good_worlds…`, `test_mut_hb10b…`.
- T2.5 Холм N = числу строк (№ 103) — `test_mut_holm_n_equals_row_count_caught_n103` (а, `compute` с N = 10 и порча p_holm_N/n_holm/Nwide/Холма разложения).
- T2.6 Холм по максимуму более поздних ключей (№ 178) — `test_registered_n_own_key_not_later_n178` (а); (б) m10: `registered_n` = максимум по `S.*.registered` → упал этот тест.
- T2.7 знак Δ / «лучше–хуже» (№ 125) — `test_mut_sign_and_better_worse_words_caught_n125`, `test_verdict_known_answers_minus_is_better` (а); (б) m5: `if delta < 0` вместо `not delta < 0` → упали оба и `test_good_worlds…`.
- T2.8 подменённое число — `test_mut_substituted_number_caught` (а: qlike, Δ к S-RCK/S-RCD, интервал, H-B10R).
- T2.9 «эквивалентно» при p ≥ 0,05; «подтверждено» при p Холма ≥ 0,05 (№ 158) — `test_mut_equivalent_word_and_confirmed_at_p_ge_005_caught_n158` (а: три мутанта `T.verdict`); (б) m4: условие p Холма снято → упали `test_verdict_known_answers…`, `test_good_worlds…`.
- T2.10 B10-DEC п. 1 без подтверждения или без набора Б — `test_mut_b10dec_1_without_confirmation_or_without_set_b_caught`, `test_decide_known_answers_each_component_is_needed` (а: `GD.decide` без условия); (б) m1 (без набора Б), m2 (без подтверждения) → упали оба и `test_good_worlds…`.
- T2.11 A-B10 п. 5 при Q(S-B10) ≥ Q(S-B10S) — `test_mut_a_b10_item5_when_q_b10_ge_q_b10s_caught`, `test_a_b10_known_answers_order_and_item5_needs_b10s` (а: `GD.a_b10` без проверки S-B10S и без S-B10C); (б) m3 → упали оба и `test_good_worlds…`.
- T2.12 ключ `S.B10.eval` после таблиц с p (№ 147); `--check` пишет (№ 123) — `test_write_puts_key_before_tables_and_check_is_read_only_n123`, `test_p_key_order_known_answers_and_mutations`; (б) m6: слияние ключа после записи таблиц → упал первый.
- T2.13 вспомогательные: константы (K = 22, N = 863/3431, m = 10, пороги, B, seed, NW-8) — `test_mut_ktrim_and_constants_changed_caught`; sha D_M, срез без 2022-02-24 — `test_mut_slice_without_day_and_dm_sha_changed_caught`; У5-S без исключения лучшего периода — `test_mut_u5s_without_exclusion_of_best_period_caught`; Σ вкладов лет — `test_mut_contributions_do_not_sum_to_delta_caught`; отказ без нулевой синтетики, слияние в несортированный CHECKPOINT, `amend` меняет только DEC — `test_s18_b10_eval_key.py`.

## T3 — мутации 10.6 (EVAL-2), по списку
- T3.1 выброшенная дата и неверный референс (π_ref ≠ x1.pi) ломают тождество (№ 138/153) — `test_mut_dropped_date_breaks_identity_caught`, `test_mut_wrong_reference_pi_breaks_identity_caught`, `test_mut_parts_not_zero_outside_active_dates_caught` (а: `M.parts` подменена; таблицы подаются и как файлы, и как «пересчёт» — ловит только тождество 6.1 / нули вне активных дат).
- T3.2 ρ_PK по всем датам, включая неактивные нули — `test_rho_pk_active_dates_only_known_answer_and_mutant_with_all_dates`, `test_mut_rho_pk_over_all_dates_and_r_c_signed_caught_by_recompute` (а); (б) m8 (`np.ones` вместо `act`) → упали оба, плюс `test_real_report…` и `test_mut_substituted_number_in_report_caught` (доки).
- T3.3 R_c по суммам со знаком вместо модулей — `test_r_c_known_answers_modulus_not_signed_sums`, тот же `…_by_recompute` (а); (б) m7 → упали оба и два теста отчёта.
- T3.4 COMP по порогу, вписанному в текст — `test_mut_comp_from_text_or_hardcoded_threshold_caught` (а: значение/текст COMP вписаны поверх условий; порог TH изменён после записи; порог в таблице ≠ TH), `test_verdict_known_answers_order_and_boundaries`; (б) m9 (литерал 0,1 вместо `TH["share_min"]` в п. 1) → упали оба и два теста отчёта.
- T3.5 «π и C обучаются» при b̂ ≠ 0 менее чем в 20 % месяцев (порог 0,005) — `test_verdict_known_answers_order_and_boundaries` (share_b 0,19 → код 1), `test_summary_uses_eps_005_for_b_and_theta_known_answer_and_mutant_eps` (а: `TH["eps_b"]` = 0,001 → доля 0,8 вместо 0,4).
- T3.6 подменённое число в отчёте — `test_mut_substituted_number_in_report_caught` (а: qlike, Δ, n, подмена в таблице при прежнем отчёте).
- T3.7 число, вписанное в генератор вручную (№ 151) — `test_mut_number_typed_into_generator_caught` (а), `test_generator_modules_have_no_hand_typed_result_numbers_and_scanner_catches_mutant` (AST-скан модулей `b10_doc*.py`); (б) m12: «Итог -0.4123 %» в `b10_doc_s3` → упали сканер, `test_real_report…`, `test_mut_substituted_number…`, `test_check_is_read_only…`.

## T4 — Ж-261
- T4.1 в `S_B10_REPORT.md` и всех `S_B10_*.csv` нет «восстановлен» / «надёжно оцен» / «идентифицирован» без отрицания; детектор ловит подложенные фразы (в т. ч. при отрицании в другом предложении) и `b10_doc.check` их отвергает — `test_report_and_dec_have_no_claims_of_reliable_parameter_recovery`, `test_claims_detector_known_answers_and_mutants`.
- T4.2 раскрытие красного M.G4 первым разделом, «передача», пометка ≥ 3 раз; мутанты (слово снято / разделы переставлены) — `test_m_g4_disclosed_first_with_word_peredacha_and_marks_on_parameters`, `test_mut_m_g4_disclosure_missing_or_not_first_caught`.
- T4.3 контрасты S-B10C/S-RCK, S-B10/S-B10C, S-B10/S-B10S, S-B10/S-B10F, S-B10 против K2 и K3 (+ S-B10P/W5-G, S-B10/S-B10P, S-RCK, S-RCD); первая таблица — в заданном порядке, с датами и n — `test_report_contains_required_contrasts_and_first_table_order`, `test_mut_first_table_row_swapped_or_missing_caught`.
- T4.4 формулировки разд. 8.6 против таблицы, «лучше» вне формулировок ловится — `test_dec_csv_wording_8_6_and_a_b10_in_report_equal_table`; `--check` отчёта только читает — `test_check_is_read_only_and_refuses_missing_report`.

## Реестр
закрыто 4 из 4 (T1–T4, все подгейты); ABANDON: 0; мутации списка 10.5 — 13 из 13 поймано (вид «а»), из них 9 дополнительно на исходнике (вид «б», копии m1…m12); 10.6 — 7 из 7 (вид «а»), 4 дополнительно на исходнике.
