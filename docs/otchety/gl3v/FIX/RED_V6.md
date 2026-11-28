# Красные тесты после выпуска FIX R6 (Р5-FIXR6)

Прогон: `pytest -q tests/test_gl3v_{fix_h_r4b,t2019,t2ust,stat,tab3,svod,pres,cov,fig4,t4fix,t1s4,fixv5b}*.py` — 26 failed, 581 passed, 1 skipped. Тесты не менялись.
Класс (а): закреплены под прежние роли и числа. Класс (г): повторная проверка по (106) (то, чего ждёт тестировщик). Класс (п): красный без связи с R6, см. примечание.
Новые значения: рекомендованная HAR-J h1 = `T1S4.h1.R1` (М17 full 0,3744, 5 параметров), h5 = `T1S4.h5.Cjfe` (0,6337, 21 параметр); точная — `T1-FULL-FINAL` (h1 КЛ1 0,3737; h5 КЛ1 0,6354); S h1 22,0 %, h5 14,4 %; XGBoost h5 S 32,9 %, h22 4,6 %; LightGBM h5 20,5 % (T3S2.R2). HAR-RV: `T1S.S1`, `T1S2.R1`, `T1U.K6x0`, `T1-U5-K6x0` — строки контроля.

| Тест | Класс | Что читать из манифеста | Новое верное значение |
|---|---|---|---|
| fix_h_r4::test_roles_table_known_answer | а | `r4.roles` | HAR-J simple/recommended h1 `T1S4.h1.R1`, h5 `T1S4.h5.Cjfe` (тест ждёт `T1S2.R1`/`T1-U5-K6x0`) |
| fix_h_r4::test_every_version_has_decision_reference | а | `verify`/ссылка решения версии | у `T1S2.R1` теперь ссылка «контроль HAR-RV (101)», тест ждёт прежний текст «прежняя простая и рекомендованная HAR-J (R5)» |
| fix_h_r4::test_reissue_keeps_old_series_and_numbers_bitwise | а | сверка с архивом | ключ (22,`T3c3.F3`,KL0): архив 5f5e6188 уже содержит `files_by_window` (R5), число версий и роли HAR-J h1/h5 изменены по заданию |
| fix_h_r4b::test_real_manifests_exact_is_most_accurate_by_dev | а | роль exact по dev, h5 XGBoost | точная XGBoost h5 — `T2S2.D1` (пара (5,XGBoost,T2U.Kv.r2) в тесте устарела с выпуска R4/R5) |
| fix_h_r4b::test_roles_table_by_59_known_answer | а | `r4.roles` | HAR-J simple и recommended h1 `T1S4.h1.R1`, h5 `T1S4.h5.Cjfe`; exact без изменений |
| fix_h_r4b::test_previous_manifests_archived_and_series_numbers_unchanged | а | `arhiv/*_5f5e6188.json`, series | архив 5f5e6188 есть; числа рядов прежних ролей те же, добавлены `T1S4.*` |
| t2019_calc::test_resolve_full_prefers_full_sibling_and_manifest_check_catches_dev_file | п | `files_by_window` T2019-единицы | воспроизводится и без R6 (манифест с `files_by_window` с выпуска Р5-FIXV, `check_manifest` на dev-файле не бросает); код t2019 не менялся в этой части |
| t2019_snap::test_new_roles_registered_before_compute_and_old_rows_kept_as_reference | а | `release`, ref/refr | новых пар в живом FIX 6 (`.F6`: HAR-J h1,h5; прежние 3 + 3), тест ждёт 3 |
| t2019_snap::test_new_roles_series_equal_old_rec_bitwise | а | то же | следствие предыдущего (не записан `T2019.LGB.both_h5` в tmp) |
| t2019_snap::test_ref_units_without_archive_empty_and_exactly_three_in_live | а | `spec.ref_units()` | справочных единиц теперь больше трёх: прежние HAR-J `.rec` (S1, K6x0) + прежние |
| stat_kl_cols::test_zh1_has_base_version_columns_equal_to_manifest, ::…[XGBoost-5] | а | `FINAL_ZH1.base_id` | XGBoost h5 база `T2S2.D1` (тест ждёт `T2U.Kv.r2`) |
| stat_res::test_signature_and_frames_h22_full_and_dev | п | `files_by_window` резерва h22 | падение `concat` по списку-заглушке: manifest h22 с `files_by_window` с R5; к R6 не относится |
| stat_seed_ni::test_pair_m17_equals_manifest_mean_of_seed_m17 | а | пары NI_FIX | пар 13 вместо 7: добавлены 6 пар контроля HAR-RV |
| stat_seed_ni::test_roles_where_base_is_not_exact_pair_member | а | NI_FIX | XGBoost h5 `T2S2.D1`; HAR-J — `T1S4.*` |
| stat_seed_ni::test_decisions_equal_t1s_and_us_reports | а | NI_FIX ключ | ключ «HAR-J FINAL (точная) против K6x0» заменён на «HAR-RV (контроль, не замена (101)): FINAL против K6x0» |
| stat_seed_ni::test_mutation_base_is_first_of_pair_is_caught | а | NI_FIX | та же причина (XGBoost h5 = T2S2.D1) |
| stat_slozh2_gen::test_s2_candidates_wait_for_check_and_recommended_have_why | а | SLOZHNOST_V2 | рекомендованные HAR-J h1/h5 — T1S4 с «почему»; строки HAR-RV — «контроль HAR-RV…» |
| svod_povtor::test_s_table_known_answers_and_general_table_unchanged | а | S-таблица SVOD | S HAR-J h1: 22,0 % (было 22,2); XGB h5 32,9; XGB h22 4,6; LGB h5 20,5 |
| cov_cells::test_recommended_versions_follow_current_fix_68_and_show_55 | а | рекомендованные | HAR-J h1 `T1S4.h1.R1`, h5 `T1S4.h5.Cjfe` |
| cov_cells::test_matrix_separates_readiness_and_scientific_goal | а | матрица COV | числа/метки HAR-J по R6 |
| cov_matrix::test_independent_check_from_verify_status_itog, ::test_figures_ready_by_verify_status_itog | г | sha итоговых файлов в `VERIFY_STATUS_ITOG.csv` | перепись tab3/fig4 изменила sha; повторная проверка (106), № 25–29 |
| cov_verify::test_real_counts_6_7_8, ::test_mutants_change_real_counts | г | то же | счётчики 6–8: (0 из 9, 0 из 9, 0 из 10) до повторной проверки |
| t1s4_roles::test_every_harj_role_in_fix_has_jump_feature[1], [5] | XPASS(strict) | роли HAR-J в FIX | ожидаемо: роли теперь со скачками, метку снимает тестировщик |
| fixv5b_cov101::test_har_j_h1_h5_marked_h22_not | а | MARK_101 в STATUSY | основание: «простая и рекомендованная — HAR-J со скачками (107); HAR-RV — контроль, не замена (101)» |
| fixv5b_cov101::test_marking_does_not_change_fix_roles | а | роли FIX | роли изменены выпуском R6 по заданию (3) |

Сверка значений с рядами: S, М17 full и NI_FIX читаются из манифестов и `STAT/NI_FIX.csv` генераторами `--check` (rc 0); отдельный пересчёт каждого числа из parquet в этом листе не делался.
