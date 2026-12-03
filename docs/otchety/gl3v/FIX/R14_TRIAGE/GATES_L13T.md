# GATES Л13-Т — тесты пометки hp.note T3S2.R2 (03.12.2026)

Файл: `tests/test_gl3v_r14h_fixh5_note.py`. Дефектов не найдено.

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `test_note_has_no_stale_claims_and_names_metadata_file`, `test_named_files_exist_and_hp_by_year_equal_across_seeds` | passed | passed |
| G2 | `test_overridden_fields_differ_from_manifest_params_or_set_by_make_params`, `test_all_years_replaced_by_record_2022_and_boost_gbdt` | passed | passed |
| G3 | `test_manifest_without_note_equals_freeze_commit` (git show 4098f1eb3) | passed | passed |
| G4 | `test_generator_note_equals_manifest` | passed | passed |
| G5 | мутанты: прежняя фраза, несуществующий файл, расхождение зёрен, число изменено вместе с пометкой | каждый ловится | passed (4 теста) |
| G7 (Л14) | `test_note_lists_equal_oracle_sets`, мутанты М5 (`max_depth` в перекрытые) и обратный (`learning_rate` в неперекрытые) | списки пометки = оракул `eng._params` (R2, зёрна 42–44, год 2022); мутанты ловятся | passed (3 теста; файл 13 passed) |
| G6 | свой файл + `tests/test_gl3v_fix*.py tests/test_gl3v_r14*.py` | 0 failed | см. отчёт |
