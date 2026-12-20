# С6‑06. Нумерация книг и заголовки cash

Уточнение [первого словаря](UNITS.md). В перечислении пропущена E_CU. Индекс 23 принадлежит E_CU, индекс 24 принадлежит E_C. Правильный порядок установлен в [fields_s606.py](../morning/fields_s606.py) до расчётов. Список состоит из REF, двенадцати дневных имён и тех же двенадцати с префиксом E_.

| Номер | Книга | Номер | Книга |
| ---: | --- | ---: | --- |
| 0 | REF | | |
| 1 | Q | 13 | E_Q |
| 2 | T | 14 | E_T |
| 3 | RH | 15 | E_RH |
| 4 | Z | 16 | E_Z |
| 5 | AD | 17 | E_AD |
| 6 | A | 18 | E_A |
| 7 | BZ | 19 | E_BZ |
| 8 | B | 20 | E_B |
| 9 | CP | 21 | E_CP |
| 10 | CF | 22 | E_CF |
| 11 | CU | 23 | E_CU |
| 12 | C | 24 | E_C |

## Заголовки

Только служебная запись CONFIRMED для искусственного cash_01 из totals01.jsonl с SHA‑256 9031911a42e4b6bac28c9afb2a23f1270b868dc8a96b5f0ad6d1fdc631371e44. Подписи 39 таблиц подтвердились до остановки на проверке V. Знак ∅ означает отсутствие заголовка в этом примере. При иных наблюдениях могут появляться столбцы. Денежных значений и подписей самих входов здесь нет.

* C — `i period net gross rf u fee xs limit`
* O — `i j part keys dates tickers losses loss_dates loss_i loss_j`
* P — `i j part field n cov corr loss`
* S — `i p n removed open open_removed top k positive share`
* V — `a b p kind n net_a net_b k_a k_b out_a out_b both`
* amounts — `path part group buys sides dates papers closed days gn gi b dv fee rf net xs unit paid hurdle breakeven stress1 stress5 daily_gn daily_gi daily_b daily_dv daily_fee daily_rf daily_net daily_xs`
* boundaries — `a control part side stage tag buys papers dates mass net`
* calendar — `part kind reason n dates papers`
* composition — `a b part group n net K`
* days — `p field key gn gi b dv u fee net rf xs exp buy sell n dates active active_dates wins positive negative zero plus minus`
* drawdown — `p i t peak bottom recovery dd sync other fall_sessions fall_days wait_sessions wait_days`
* evening — `path part day_buys gn_day gn_night gn_delta gi_day gi_night gi_delta b_day b_night b_delta dv_day dv_night dv_delta fee_day fee_night fee_delta rf_day rf_night rf_delta net_day net_night net_delta add_net xs_day xs_night xs_delta add_xs`
* events — `path part category stage n dates papers`
* execution — `path session part state reason own n dates symbols allowed selected filled fill_dates fill_names wait_n wait paid_wait_n paid_wait gap exit_gap late same_open changed zero_v unclosed`
* funnel — `path part stage n dates papers share_n base_n share_dates base_dates share_papers base_papers`
* hours — ∅
* loss_counts — `p n dates`
* loss_pairs — `p ticker AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR`
* masks — `a b part metric grid L N mask U D winner win_U win_D T corrected n nmax holm`
* matched — `a control part weight D m1 m2 gn gi b dv fee rf net xs gross`
* means — `a control part side stage buys papers dates mass gn gi b dv fee rf net xs gross decision_L decision_U decision_H decision_F decision_P decision_W8 entry_L entry_U entry_H entry_F entry_P entry_W8`
* morning — `left right part a b free_a free_b fill_a fill_b n dates papers net_left net_right`
* omissions — `a b part metric axis key active change original effect remainder`
* pairs — `a b part X_a K_a net_a X_b K_b net_b delta_X pass_X X_B7_n X_B7_nmax X_B4_n X_B4_nmax delta_K pass_K K_B7_n K_B7_nmax K_B4_n K_B4_nmax delta_net`
* price — `path part leg n positive sum`
* quantiles — ∅
* replacement — `path part case status n dates papers ask asked_ref net ref`
* reservation — `path part decisions requests negative lowest deficit final pending marked`
* sales — `path part sale buys sides dates papers closed days gn gi b dv fee rf net xs unit paid hurdle breakeven stress1 stress5 hold delay exit_gap`
* scores — `p view sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct mera without_best5 vhodov ekspoziciya_pct 2015 2016 2017 2018 2019 2020 2021`
* sensitivity — `a control part omission weight cells stable left_dates raw_left_dates left_buys raw_left_buys left_papers raw_left_papers right_dates raw_right_dates right_buys raw_right_buys right_papers raw_right_papers original original_m1 original_m2 original_sign original_num original_den fresh fresh_m1 fresh_m2 fresh_sign fresh_num fresh_den exact exact_m1 exact_m2 exact_sign exact_num exact_den`
* state — `path session part state n dates symbols allowed selected filled fill_dates fill_names wait_n wait paid_wait_n paid_wait gap exit_gap late same_open changed zero_v unclosed`
* strata — `a control part side ticker band n weight mean contribution`
* support — `center control part group keys dates tickers status`
* tests — `center key passed stage missing unstable`
* ticker_quarter — `i t quarter gn gi b dv u fee net rf xs exp buy sell p`
* ticker_year — `i t year gn gi b dv u fee net rf xs exp buy sell p`
* time — `path session part own n dates symbols allowed selected filled fill_dates fill_names wait_n wait paid_wait_n paid_wait gap exit_gap late same_open changed zero_v unclosed`
* trades — ∅
