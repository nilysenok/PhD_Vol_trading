# GATES — AM-FEAT, тестировщик (13.11.2026)

Тесты: `tests/test_s18_am_feat.py`, `test_s18_am_feat_real.py`, `test_s18_am_feat_pit.py`, `test_s18_am_feat_cli.py`; помощник `tests/s18_am_feat_helpers.py`.
Мутанты: `<scratchpad>/am_mut_feat/am_feat_{m1,m3,m9,m10}.py` (копии `am_feat.py` на 18:30 по `date`, подключение — `AM_FEAT_PATH`).

## T1 — все тесты проходят на коде автора
CHECK: python3 -m pytest tests/test_s18_am_feat.py tests/test_s18_am_feat_real.py tests/test_s18_am_feat_pit.py tests/test_s18_am_feat_cli.py -q -p no:cacheprovider
EXPECT: 0 failed
EVIDENCE: 18:41: `40 passed in 101.04s` (после правки автором NaN-головы `trunc22`; до неё 3 теста были красными — см. отчёт)

## T2 — AM-M3 (граница окна L − τ − 1) ловится
CHECK: AM_FEAT_PATH=<sp>/am_mut_feat/am_feat_m3.py python3 -m pytest tests/test_s18_am_feat.py tests/test_s18_am_feat_real.py -q
EXPECT: падает
EVIDENCE: `14 failed, 9 passed`; в том числе `test_known_answer_audit_example_5_2_span_3`, `test_a_equal_one_gives_wmean_mask_and_values_boundary`, `test_amt_equals_feat_parquet_1e13_and_same_nan_mask_am_m3`

## T3 — AM-M9 (склейка через остановку 2022) ловится
CHECK: AM_FEAT_PATH=<sp>/am_mut_feat/am_feat_m9.py python3 -m pytest tests/test_s18_am_feat.py tests/test_s18_am_feat_real.py -q
EXPECT: падает
EVIDENCE: `10 failed, 13 passed`; в том числе `test_window_does_not_cross_gap_segment_am_m9`, `test_gap_segment_truncation_flag_and_no_leak_of_previous_segment_values`, `test_34_dates_where_window_22_touches_segment_start_on_dm`

## T4 — AM-M10 (τ включает оборот самой сессии) ловится
CHECK: AM_FEAT_PATH=<sp>/am_mut_feat/am_feat_m10.py python3 -m pytest tests/test_s18_am_feat.py tests/test_s18_am_feat_real.py -q
EXPECT: падает
EVIDENCE: `14 failed, 9 passed`; в том числе `test_age_excludes_own_turnover_am_m10`, `test_known_answer_audit_example_5_2_span_3`

## T5 — AM-M1 (a_{d+1} в окне дня d) ловится
CHECK: AM_FEAT_PATH=<sp>/am_mut_feat/am_feat_m1.py python3 -m pytest tests/test_s18_am_feat_pit.py -q
EXPECT: падает
EVIDENCE: `8 failed, 5 passed`; `test_corruption_after_d_does_not_change_rows_up_to_d_bitwise_am_m1[AM-*]` (5 дат). Для AMP (a_shift = a_{r−252}) мутант утечки не даёт — тесты AMP проходят, это ожидаемо

## T6 — `--check*` только читают (AM-M8)
CHECK: `test_cli_check_ok_and_reads_only_am_m8` (3 режима, снимок sha256 четырёх каталогов до/после)
EXPECT: код 0, «ОК», снимок равен
EVIDENCE: входит в T1; контроль самого снимка — `test_snapshot_detects_new_and_changed_file_positive_control`
