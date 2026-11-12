# GATES — S-T-DATA, тесты (тестировщик), 12.11.2026

Основа: `docs/zadaniya/2026-11-12_t_data_testy.md`, `S_T_SPEC.md` разд. 2, 3, 6, 8, 11.1, 11.6. Мутанты — копии модулей в `<scratchpad>/t_mut_data/<m>/` (scratchpad = /private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad); подключаются переменной `T_DATA_MUT_DIR` (подмена `models_v2.s18.t_data[_chk]` в процессе pytest). Код автора не правился.
Команда мутанта M: `T_DATA_MUT_DIR=<scratchpad>/t_mut_data/M python3 -m pytest tests/test_s18_t_data_lab.py tests/test_s18_t_data_c0.py tests/test_s18_t_data_real.py -q` (ожидается код 1).

## T1 — тесты проходят на реализации автора
CHECK: python3 -m pytest tests/test_s18_t_data*.py -q
EXPECT: все passed, 0 failed
EVIDENCE: 26 passed in 2.85s (код 0)

## T2 — T-M1 (лаг берёт бар k+1; мутант m1)
CHECK: T_DATA_MUT_DIR=…/m1 pytest (3 файла)
EXPECT: failed ≥ 1
EVIDENCE: 6 failed, 20 passed (test_lag_cols_are_previous_bars_not_next, known_answer_*, identity_nesting_and_oracle, labels_row_equals_independent_oracle, rev_gain)

## T3 — T-M2 (лаг через ночь, k = 0 берёт последний бар s−1; мутант m2)
CHECK: то же, m2
EXPECT: failed ≥ 1
EVIDENCE: 1 failed, 25 passed (test_labels_row_equals_independent_oracle_real_lag_perm_and_shift)

## T4 — T-M3 (SBER в пуле фактора; мутант m3)
CHECK: то же, m3
EXPECT: failed ≥ 1
EVIDENCE: 1 failed, 25 passed (test_factor_does_not_use_sber_and_is_pit_bitwise)

## T5 — T-M4 (перестановка А1 меняет и столбец f_k; мутант m4)
CHECK: то же, m4
EXPECT: failed ≥ 1
EVIDENCE: 1 failed, 25 passed (test_labels_row_equals_independent_oracle_real_lag_perm_and_shift)

## T6 — T-M8 (сдвиг А1b с переносом, wrap-around по сессиям; мутант m8)
CHECK: то же, m8
EXPECT: failed ≥ 1
EVIDENCE: 2 failed, 24 passed (test_labels_identity_and_a1b_nan_exactly_before_first_plus_252_no_wraparound; test_row_of_session_s_ignores_all_later_bars_bitwise)

## T7 — T-M9 (C0 без обрезки по 2017-12-29; мутант m9)
CHECK: то же, m9
EXPECT: failed ≥ 1
EVIDENCE: 3 failed, 23 passed (test_c0_rows_known_answer_*, test_c0_rows_never_read_dates_from_2018_*, test_check_and_check_c0_only_read)

## T8 — T-M14 (ŝ_L с другим знаменателем; мутанты m14a — без u_m, m14b — p_m)
CHECK: то же, m14a и m14b
EXPECT: failed ≥ 1 на каждом
EVIDENCE: m14a 3 failed, 23 passed; m14b 3 failed, 23 passed (test_feat_equals_oracle_denominator_*, real_labels_identity_*, check_and_check_c0_only_read)

## T9 — T-M11 (`t_data --check` пишет файл; m11a — правит выход и убирает собственную сверку хэша, m11b — пишет новый файл)
CHECK: то же, m11a и m11b (пути подменены на копии во tmp; исходные выходы не затронуты)
EXPECT: failed ≥ 1 на каждом
EVIDENCE: m11a 1 failed, 25 passed; m11b 1 failed, 25 passed (test_check_and_check_c0_only_read)

## T10 — тесты и мутанты не писали в data/ и docs/ (класс № 145)
CHECK: ls -la data/regen/harj_struct/T/{labels,feat_t}.parquet docs/otchety/harj_struct/S_T_C0.csv S_T_DATA.md после всех прогонов
EXPECT: mtime прежние (22:09, запись автора)
EVIDENCE: labels.parquet, feat_t.parquet, S_T_C0.csv, S_T_DATA.md — 22:09; `.bak` нет (rckt*.parquet 22:13 — лист T-WALK, не мои)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0

Мутации спецификации разд. 11.6 для T-DATA: T-M1, T-M2, T-M3, T-M4, T-M8, T-M9, T-M14, T-M11 — все пойманы.
Не покрыто тестами (доложено): `--check-pit` и `--check-ctl` на реальных данных (тяжёлые, `c_data.build_inputs`) — их содержание (PIT строки, контроли) покрыто синтетикой; границы мутаций проверены только в той форме, что описана выше.
