# С6‑07. Заголовки искусственных сводок

Основание — три записи CONFIRMED в totals01.jsonl, SHA‑256
61dbce43baf6228a4a9df32cf801c6175c55b744fc93b28e4e4d165b28b39d32.

В каждой строке таблицы один вариант порядка полей. Совпадающие
варианты объединены. Схема отражает только искусственные примеры.
Имена разделены пробелом. Чтение таблиц требует отдельного решения.

[Единицы](UNITS.md) · [Проверка](SAMPLES.md)

| Таблица | Наборы | Поля в порядке записи |
|---|---|---|
| C | cash_01, oracle_01, matrix_01 | i period net gross rf u fee xs limit |
| O | cash_01, oracle_01, matrix_01 | i j part keys dates tickers losses loss_dates loss_i loss_j |
| P | cash_01, oracle_01, matrix_01 | i j part field n cov corr loss |
| S | cash_01, oracle_01, matrix_01 | i p n removed open open_removed top k positive share |
| V | cash_01, oracle_01, matrix_01 | a b p kind n net_a net_b k_a k_b out_a out_b both |
| amounts | cash_01, oracle_01, matrix_01 | path part group buys sides dates papers closed days gn gi b dv fee rf net xs unit paid hurdle breakeven stress1 stress5 daily_gn daily_gi daily_b daily_dv daily_fee daily_rf daily_net daily_xs |
| boundaries | cash_01, oracle_01, matrix_01 | a control part side stage tag buys papers dates mass net move |
| calendar | cash_01, oracle_01, matrix_01 | part kind reason n dates papers |
| clock | cash_01, oracle_01, matrix_01 | path part session entry sale n sides net |
| composition | cash_01, oracle_01, matrix_01 | a b part group n net K |
| days | cash_01, oracle_01, matrix_01 | p field key gn gi b dv u fee net rf xs exp buy sell n dates active active_dates wins positive negative zero plus minus |
| distribution | cash_01, oracle_01, matrix_01 | a control part side stage field mean q10 q50 q90 |
| drawdown | cash_01, oracle_01, matrix_01 | p i t peak bottom recovery dd sync other fall_sessions fall_days wait_sessions wait_days |
| effects | cash_01, oracle_01, matrix_01 | a control part metric added lost common delta |
| entry_bridge | cash_01, oracle_01, matrix_01 | path part gross_entry gross_financial gross_carry net_entry net_financial net_carry xs_entry xs_financial xs_carry rf_entry rf_financial rf_carry fee_entry fee_financial fee_carry common_rf_changed common_changed requests direct direct_dates direct_tickers status fixed_X |
| evening | cash_01, oracle_01, matrix_01 | path part day_buys gn_day gn_night gn_delta gi_day gi_night gi_delta b_day b_night b_delta dv_day dv_night dv_delta fee_day fee_night fee_delta rf_day rf_night rf_delta net_day net_night net_delta add_net xs_day xs_night xs_delta add_xs |
| events | cash_01, oracle_01, matrix_01 | path part category stage n dates papers |
| execution | cash_01, oracle_01, matrix_01 | path session part state reason own n dates symbols allowed selected filled fill_dates fill_names wait_n wait paid_wait_n paid_wait gap exit_gap late same_open changed zero_v unclosed |
| funnel | cash_01, oracle_01, matrix_01 | path part stage n dates papers share_n base_n share_dates base_dates share_papers base_papers |
| highs | cash_01, oracle_01, matrix_01 | part stage ticker n dates papers distinct_H1 distinct_H2 equal flat1 flat2 flat_both repeat1 repeat2 only_flat |
| hours | cash_01 | ∅ |
| hours | oracle_01, matrix_01 | p field key gn gi b dv u fee net n dates active active_dates wins positive negative zero plus minus |
| joint | cash_01, oracle_01, matrix_01 | i j part dates below_i below_j joint deepest_both loss_i loss_j |
| lists | cash_01, oracle_01, matrix_01 | a control part common added lost rank_changed out_changed posting_changed cost_changed slot_changed night_changed skips_only n k fixed b status upper_move upper_net upper_xs upper_K5 |
| loss_counts | cash_01, oracle_01, matrix_01 | p n dates |
| loss_pairs | cash_01, oracle_01, matrix_01 | p ticker AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR |
| masks | cash_01, oracle_01, matrix_01 | a b part metric grid L N mask U D winner win_U win_D T corrected n nmax holm |
| matched | cash_01, oracle_01, matrix_01 | a control part weight gn gi b dv fee rf net xs gross move width location jump w_position entry_H2 entry_C14 move_D move_m1 move_m2 net_D net_m1 net_m2 |
| means | cash_01, oracle_01, matrix_01 | a control part side stage buys papers dates mass gn gi b dv fee rf net xs gross move width location jump w_position entry_H2 entry_C14 |
| morning | cash_01, oracle_01, matrix_01 | left right part a b free_a free_b fill_a fill_b n dates papers net_left net_right |
| omissions | cash_01, oracle_01, matrix_01 | a b part metric axis key active change original effect remainder |
| pairs | cash_01, oracle_01, matrix_01 | a b part X_a K_a net_a X_b K_b net_b delta_X pass_X X_B7_n X_B7_nmax X_B4_n X_B4_nmax delta_K pass_K K_B7_n K_B7_nmax K_B4_n K_B4_nmax delta_net |
| price | cash_01, oracle_01, matrix_01 | path part leg n positive sum |
| quantiles | cash_01, oracle_01, matrix_01 | p field key measure n available mean q10 median q90 |
| ranked | cash_01, oracle_01, matrix_01 | path part buys carry rights_day rights_night h1 h5 h10 gn gi b dv fee rf net xs move gross K1 K5 K10 |
| replacement | cash_01, oracle_01, matrix_01 | path part case status n dates papers ask asked_ref net ref |
| reservation | cash_01, oracle_01, matrix_01 | path part decisions requests negative lowest deficit final pending marked |
| sales | cash_01, oracle_01, matrix_01 | path part sale buys sides dates papers closed days gn gi b dv fee rf net xs unit paid hurdle breakeven stress1 stress5 hold delay exit_gap |
| scaled | cash_01, oracle_01, matrix_01 | a control part dates exp_a exp_b scale_a scale_b net xs K5 |
| scores | cash_01, oracle_01, matrix_01 | p view sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct mera without_best5 vhodov ekspoziciya_pct 2015 2016 2017 2018 2019 2020 2021 |
| sensitivity | cash_01, oracle_01, matrix_01 | a control part omission weight cells left_dates raw_left_dates left_buys raw_left_buys left_papers raw_left_papers right_dates raw_right_dates right_buys raw_right_buys right_papers raw_right_papers axis stable original original_positive_mass original_upper original_left original_right original_sign original_m1 original_m2 fresh fresh_positive_mass fresh_upper fresh_left fresh_right fresh_sign fresh_m1 fresh_m2 exact exact_positive_mass exact_upper exact_left exact_right exact_sign exact_m1 exact_m2 |
| state | cash_01, oracle_01, matrix_01 | path session part state n dates symbols allowed selected filled fill_dates fill_names wait_n wait paid_wait_n paid_wait gap exit_gap late same_open changed zero_v unclosed |
| strata | cash_01, oracle_01, matrix_01 | a control part side ticker band n weight net move width location jump w_position entry_H2 entry_C14 |
| substitution | cash_01, oracle_01, matrix_01 | path part group n dates tickers buys supported gross_old gross_night gross_day gross net_old net_night net_day net xs_old xs_night xs_day xs rf_old rf_night rf_day rf fee_old fee_night fee_day fee |
| support | cash_01, oracle_01, matrix_01 | center control part group keys dates tickers status |
| tests | cash_01, oracle_01, matrix_01 | center key passed stage missing unstable |
| threshold | cash_01, oracle_01, matrix_01 | path part buys sides carried night paid funding balance breakeven unit target gap stress1 stress5 |
| ticker_quarter | cash_01, oracle_01, matrix_01 | i t quarter gn gi b dv u fee net rf xs exp buy sell p |
| ticker_year | cash_01, oracle_01, matrix_01 | i t year gn gi b dv u fee net rf xs exp buy sell p |
| time | cash_01, oracle_01, matrix_01 | path session part own n dates symbols allowed selected filled fill_dates fill_names wait_n wait paid_wait_n paid_wait gap exit_gap late same_open changed zero_v unclosed |
| trades | cash_01, oracle_01, matrix_01 | p field key net gross fee xs k n turn omitted unclosed |
| trimmed | cash_01, oracle_01, matrix_01 | path pct part buys removed net after_rate sd sharpe |
