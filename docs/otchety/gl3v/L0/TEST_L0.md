# TEST_L0 — тесты общего модуля `models_v2/gl3v/common` (лист L0-T, 26.11.2026)

Статус: тесты, не результат расчёта. Код модуля не менялся. Тестировщик — не автор L0.

## Как запускать
- Все: `python3 -m pytest tests/test_gl3v_common_*.py -q` — 129 passed, 2 xfailed, ≈ 11 с (измерено 26.11).
- По модулям: `…_wf.py`, `…_data.py`, `…_stats.py`, `…_evalq.py`, `…_reestr.py`, `…_diss.py`, `…_check.py` (CLI).
- Мутанты — **копии модуля в scratchpad** (`tests/gl3v_helpers.py::mutant`, каталог `GL3V_MUT_DIR`, по умолчанию
  `…/scratchpad/gl3v/L0T/mut/<модуль>__<мутант>.py`); основной файл не правится. Скрипт мутантов = сами тесты
  `test_*_mutant_caught[<имя>]`: копия делается подстановкой «старое → новое» (старое обязано встретиться ровно один раз,
  иначе тест красный — защита от устаревших якорей). Каждый мутант прогоняется через те же проверки (`props`), что и
  настоящий код; тест зелёный, только если мутант ПАДАЕТ.
- Схема: `props(модуль)` — инварианты на известных ответах; `test_*_real` — настоящий код проходит; мутанты — падают.

## Что проверяется (известные ответы)
- **data** (синтетический parquet 3 бумаги 2017–2022, строки перемешаны): scope dev — ни даты, ни t⁺ > 31.12.2021; цели
  считаются ПОСЛЕ отсечки (последние h строк бумаги = NaN при наличии будущих данных в файле); y{h}, yc{h}, tp{h},
  rv_w0/rv_m0 (окна 5/22 без сдвига); медиана обучающей части ≤ 2017-12-31 по всем бумагам, пустая → 0, `rv` не
  заполняется; pit_v3/mix (`rv_pit`, внешние из pit, цели диссертации); отказы; `assert_scope` (граница включена).
  Реальные данные: dev = префикс full, ровно 17·h NaN целей, 17 бумаг.
- **wf**: очистка по t⁺ (не по t), подшаги Q/M, `skip_years`, `diss` (год t < Y−1, val = Y−1, очистки нет), окно (граница
  строго `>`), отказы, `walk`.
- **stats**: лаги `max(h−1,1)`, `auto_lag`; простое t (ddof=1), NW по независимой записи LRV, DK по независимой записи
  (и равенство NW на сбалансированной панели); знак (alt лучше → t > 0); дневной ряд = среднее по бумагам; блоки
  бутстрапа max(h,10) (шпион на `_circ_idx` + независимая запись бутстрапа с тем же rng); Холм (m ≠ число строк, cummax,
  потолок 1, порядок); MCS (порядок исключения, монотонность p, лучшая p = 1).
- **evalq**: QLIKE, строгое выравнивание (KeyMismatch, не пересечение), rv ≤ 0, D1 ≠ D2, 2026 отдельно, преимущество %.
- **reestr**: дубль по паре (id, h), не по позиции; регистрация до результата; результат один раз; файл только растёт
  (прежние байты — префикс); N программы = уникальные пары + N_PRIOR (только `in_n = yes`).
- **diss = печать**: переобучение HAR-J в `wf.walk(mode='diss')` на панели `fill='median'` даёт D1 0,5241 / 0,7958 / 0,9608
  (независимая запись HAR-J, не `check11`); три мутанта wf не воспроизводят печать.

## Мутанты (110 в быстрых файлах + 3 в `diss`)
**data (21):** cut_dev_2022; no_date_filter_in_load; targets_before_cut; assert_scope_ignores_tplus; assert_scope_date_ge;
assert_scope_tplus_ge; y_shift_h_plus_1; yc_includes_day_t; tp_shifted; rv_w0_shifted_by_one; rv_m0_window_21;
median_over_all_dates; median_fills_rv; nonnumeric_median_nan; tickers_not_filtered; no_sort; pairs_scales_swapped;
pairs_tp_of_h1; rv_pit_name_in_mix; pit_overrides_rv; fill_allowed_for_pit.
**wf (14):** purged_cleans_by_t_not_tplus; purged_by_t_and_no_assert; substep_sees_pair_after_start;
boundary_tplus_equals_start_allowed; skip_years_ignored; diss_train_overlaps_val; diss_val_wrong_year; diss_purges_by_tplus;
window_boundary_inclusive; window_ignored; quarter_is_two_months; test_period_includes_next_start; walk_keeps_empty_steps;
dev_steps_reach_2022.
**stats (38):** ddof0_simple; lrv_gamma0_ddof0; lrv_weight_not_bartlett; lrv_no_autocov; lag_zero_for_h1; lag_is_h;
auto_lag_exponent; dm_nw_is_simple_no_nw; dm_nw_lag_zero; dm_dk_lag_zero; daily_diff_sign; dm_simple_sign; daily_diff_sum;
p1_wrong_tail; p2_not_doubled; dk_wrong_n; dk_no_centering; boot_block_below_10; boot_block_is_min;
boot_resamples_with_block_1; boot_rel_inverted; boot_point_rel_inverted; boot_pool_by_dates_mean; boot_ci_levels;
boot_diff_sign; circ_no_wrap; circ_floor_blocks; holm_no_cummax; holm_no_cap; holm_n_is_row_count (№ 103);
holm_order_not_restored; holm_bonferroni; holm_m_less_allowed; mcs_eliminates_best; mcs_p_not_cummax; mcs_tmax_min;
mcs_p_direction; mcs_best_p_not_one.
**evalq (21):** qlike_sign; qlike_ratio_inverted; align_keeps_rv_zero; align_no_rv_filter; align_no_dup_check;
align_f_zero_allowed; align_f_nan_allowed; align_no_length_check; align_no_date_check; align_no_ticker_check;
align_rv_tolerance_loose; align_no_rv_check; d1_is_pooled; d1_years_include_all; d2_is_mean_of_years; years_d1_with_2026;
y2026_wrong_year; rel_adv_inverted; rel_adv_not_percent; table_n_all_rows; by_ticker_all_years.
**reestr (16):** append_rewrites_file; dup_by_position_last_row_only (№ 164); dup_by_id_only; dup_check_removed;
record_without_registration (запись после расчёта); record_twice_allowed; record_ignores_h; scope_unchecked; h_any_int;
id_not_required; n_prior_ignores_in_n; n_program_counts_rows (N = число строк); n_program_counts_ids; n_program_all_scopes;
header_every_time; record_overwrites_reg_fields.
**diss (3, `test_diss_mutants_do_not_reproduce_print`):** diss_val_overlap; diss_purged_by_tplus; diss_test_wrong_year.

Эквивалентные мутанты (отброшены, не засчитаны): `bool` как `h` в `reestr._h` (`str(True)` = «True» и так не в списке).

## Найденные дефекты (код не менялся; тесты xfail strict)
1. **Гонка шапки реестра** — `test_reestr_first_writers_write_one_header`. `_append` вычисляет `new` (файла нет / пуст) ДО
   `flock`: два первых писателя пустого реестра оба пишут шапку; вторая шапка читается `read()` как строка данных
   (в живом прогоне 4 потоков получено 41 строку вместо 40). Условие: одновременный первый запуск двух разработчиков.
2. **Дубль пары при одновременной регистрации** — `test_reestr_register_same_pair_race_writes_one_row`. Проверка дубля
   (`read`) и дозапись (`_append`) не под одной блокировкой: две одновременные `register` одной пары `(id, h)` обе
   проходят и пишут две `reg`-строки; N программы (`n_program`) считает уникальные пары, но реестр уже нарушает
   «регистрация один раз». Это то место, о котором предупреждено в задании («register должен дописывать атомарно»).
   Параллельная запись РАЗНЫХ пар в файл с готовой шапкой целостна (тест `…concurrent_distinct_rows_all_intact` зелёный).
Когда автор L0 починит (один `flock` на проверку и запись, `new` — после блокировки), оба xfail станут XPASS и красными
(strict) — тогда снять `xfail`.

## Ограничения
- Тесты data на синтетике проверяют логику; соответствие реальным файлам — `test_real_dev_panel_has_nothing_from_2022`
  и CLI-проверки (`test_gl3v_common_check.py`: `--scope-guard --wf-guard --data-modes --repro --diss-repro`).
- `StopIteration`/`bool` в `window` (`window=True` проходит как 1) не считал дефектом: не влияет на расчёты.
- Шкала С и таблицы «по режимам» в L0 не реализованы — не тестировались.
